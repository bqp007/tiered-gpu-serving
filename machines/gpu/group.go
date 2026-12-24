package main

import (
	"cmp"
	"context"
	"crypto/subtle"
	"errors"
	"log"
	"slices"
	"sync"
	"time"
)

type state string

const (
	off      state = "off"     // no server; waits for its turn to load
	loading  state = "loading" // from disk
	asleep   state = "asleep"  // in system RAM. Its requests in progress, if any, are paused
	waking   state = "waking"  // on its way to awake
	awake    state = "awake"
	sleeping state = "sleeping" // on its way to asleep
	leaving  state = "leaving"  // takes no new requests, ends those it has, then sleeps: another model must load
)

var (
	errNotReady = errors.New("a load from disk is in the way: ask another copy")
	errNotFree  = errors.New("a busy model would have to pause: ask another copy")
	errNoRoom   = errors.New("no room on the GPU within the wait limit")
)

// loadPatience is how long a load waits for idle models to leave. After that, busy ones let it in too.
const loadPatience = time.Minute

// Group decides which models are awake. All fields, and those of its members, belong to mu.
type Group struct {
	mu      sync.Mutex
	roomMB  int
	members []*Member
	queue   []*turn // oldest first
	alarm   *time.Timer
}

// Member is one deployment's copy on this GPU.
type Member struct {
	MemberConfig
	state    state
	server   *server // nil when off
	retired  bool    // no longer in the settings; stays until its requests have ended
	used     time.Time
	turnFrom time.Time     // its turn on the GPU counts from here; zero: its paused requests do not go on yet
	slept    time.Duration // how long its last sleep took
	woke     time.Duration // and its last wake, until its paused requests went on
	failures int           // loads in a row that did not succeed
	counts   counts
}

// turn is a request that waits for an awake member, or a member that needs the GPU itself: to load, or to go on with
// its paused requests.
type turn struct {
	member *Member
	came   time.Time
	result chan error // of a request
	ifFree bool       // only if no busy member has to pause for it

	// Set when a request is let in: the server to ask, and what ends when that server gets stuck.
	server *server
	stuck  context.Context
}

func (m *Member) busy() bool   { return m.server != nil && m.server.requests > 0 }
func (m *Member) paused() bool { return (m.state == asleep || m.state == sleeping) && m.busy() }

// turnLeft is how long a busy member stays awake at least: as long as its sleep and its wake take, counted from the
// moment its requests go on. So every answer advances with each turn, and the GPU works at least half of the time.
func (m *Member) turnLeft() time.Duration {
	if m.turnFrom.IsZero() {
		return time.Minute // its first progress ends this
	}
	return m.slept + m.woke - time.Since(m.turnFrom)
}

// Apply loads new members, lets those that left end their requests, and does both for a changed command. The others go
// on.
func (g *Group) Apply(settings Settings) {
	g.mu.Lock()
	defer g.mu.Unlock()
	var members []*Member
	for _, config := range settings.Members {
		i := slices.IndexFunc(g.members, func(m *Member) bool { return m.Name == config.Name && !m.retired })
		if i >= 0 && slices.Equal(g.members[i].Command, config.Command) {
			g.members[i].MemberConfig = config
			members = append(members, g.members[i])
			g.members = slices.Delete(g.members, i, i+1)
			continue
		}
		member := &Member{MemberConfig: config, state: off}
		members = append(members, member)
		g.queue = append(g.queue, &turn{member: member, came: time.Now()})
	}
	for _, m := range g.members {
		m.retired = true
		if m.server == nil {
			continue
		}
		members = append(members, m) // it holds GPU memory until its server has ended
		if m.busy() {
			time.AfterFunc(drainLimit, m.server.kill)
		} else {
			m.server.kill()
		}
	}
	g.roomMB, g.members = settings.RoomMB, members
	g.plan()
}

// Stop ends all servers at once.
func (g *Group) Stop() {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, m := range g.members {
		if m.server != nil {
			m.server.kill()
		}
	}
}

// WithKey returns the member that a request is for. A member without a key has the GPU to itself, and takes all.
func (g *Group) WithKey(key string) *Member {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, m := range g.members {
		if !m.retired && (m.Key == "" || subtle.ConstantTimeCompare([]byte(m.Key), []byte(key)) == 1) {
			return m
		}
	}
	return nil
}

// Ready says whether requests can reach the member without a load from disk, and its server is not stuck. Without a
// name, it says so of all members.
func (g *Group) Ready(name string) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	found := false
	for _, m := range g.members {
		if m.retired || name != "" && m.Name != name {
			continue
		}
		found = true
		if m.state == off || m.state == loading || m.state == leaving || m.server.stuck.Err() != nil {
			return false
		}
	}
	return found
}

// Enter returns when the member is awake. The request may pause later, but it keeps its server until Leave.
func (g *Group) Enter(ctx context.Context, m *Member, ifFree bool) (*turn, error) {
	t := &turn{member: m, came: time.Now(), result: make(chan error, 1), ifFree: ifFree}
	g.mu.Lock()
	limit := time.Duration(m.WaitS * float64(time.Second))
	g.queue = append(g.queue, t)
	g.plan()
	g.mu.Unlock()

	ctx, cancel := context.WithTimeoutCause(ctx, limit, errNoRoom)
	defer cancel()
	var err error
	select {
	case err = <-t.result:
		g.mu.Lock()
	case <-ctx.Done():
		g.mu.Lock()
		if i := slices.Index(g.queue, t); i >= 0 {
			g.queue = slices.Delete(g.queue, i, i+1)
			err = context.Cause(ctx)
			g.plan()
		} else {
			err = <-t.result // it was let in at the last moment
		}
	}
	defer g.mu.Unlock()
	m.counts.waited(time.Since(t.came), err)
	return t, err
}

func (g *Group) Leave(t *turn) {
	g.mu.Lock()
	defer g.mu.Unlock()
	t.server.requests--
	if m := t.member; m.server == t.server { // else the member has a new server already
		m.used = time.Now()
		if m.retired && !m.busy() {
			m.server.kill()
		}
	}
	g.plan()
}

// plan lets requests in and gives the GPU to the oldest turn. It runs after each change, with mu held.
//
// Requests for an awake member come first, so a wake serves all who waited for it. After that, while the oldest turn
// waits for room, no younger one may take room: so each turn comes, however busy the awake members are.
func (g *Group) plan() {
	g.settle()
	for _, m := range g.members {
		if m.state == leaving && !m.busy() {
			g.sleep(m)
		}
	}
	waiting := false // the oldest turn, for room
	next := time.Hour
	for i := 0; i < len(g.queue); i++ { // a pause adds a turn at the end
		t := g.queue[i]
		m, load := t.member, t.member.state == off
		if m.state != asleep && !load || g.loadInTheWay(m) {
			continue
		}
		if left := loadPatience - time.Since(t.came); load && left > 0 {
			next = min(next, left)
			continue
		}
		leavers, enough := g.leavers(m, func(o *Member) bool { return load || !o.busy() || o.turnLeft() <= 0 })
		if t.ifFree && (!enough || slices.ContainsFunc(leavers, (*Member).busy)) {
			t.result <- errNotFree
			g.queue = slices.Delete(g.queue, i, i+1)
			i--
			continue
		}
		if waiting {
			continue
		}
		waiting = !enough || !g.enter(m, leavers)
		if !enough {
			for _, o := range g.members {
				if left := o.turnLeft(); o.state == awake && o.busy() && left > 0 {
					next = min(next, left)
				}
			}
		}
	}
	if !waiting && !slices.ContainsFunc(g.members, (*Member).paused) {
		for _, t := range g.queue { // loads take the room that nobody else needs now, side by side
			if t.member.state != off {
				continue
			}
			leavers, enough := g.leavers(t.member, func(o *Member) bool { return !o.busy() })
			if enough && !g.enter(t.member, leavers) {
				break
			}
		}
	}
	g.settle() // for the states that changed here
	if g.alarm != nil {
		g.alarm.Stop()
	}
	g.alarm = time.AfterFunc(next, func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		g.plan()
	})
}

// settle ends the turns that have nothing to wait for: the member is awake, or cannot be soon.
func (g *Group) settle() {
	g.queue = slices.DeleteFunc(g.queue, func(t *turn) bool {
		m := t.member
		if t.result == nil {
			return m.state == off && m.retired || m.state != off && !m.paused()
		}
		notSoon := m.state == off || m.state == loading || m.state == leaving || m.state == asleep && g.loadInTheWay(m)
		switch {
		case m.retired || notSoon:
			t.result <- errNotReady
		case m.server.stuck.Err() != nil:
			t.result <- errStuck
		case m.state == awake:
			m.server.requests++
			t.server, t.stuck = m.server, m.server.stuck
			t.result <- nil
		default:
			return false
		}
		return true
	})
}

// leavers returns the members that must sleep so that m fits, of those that `may`, and whether that is enough: idle
// ones first, the longest unused first.
func (g *Group) leavers(m *Member, may func(*Member) bool) (chosen []*Member, enough bool) {
	soon := m.MemoryMB // when all that are on their way have arrived
	var candidates []*Member
	for _, o := range g.members {
		if o.state == awake || o.state == loading || o.state == waking {
			soon += o.MemoryMB
		}
		if o.state == awake && may(o) {
			candidates = append(candidates, o)
		}
	}
	slices.SortFunc(candidates, func(a, b *Member) int {
		return cmp.Or(cmp.Compare(min(a.server.requests, 1), min(b.server.requests, 1)), a.used.Compare(b.used))
	})
	for _, o := range candidates {
		if soon > g.roomMB {
			soon -= o.MemoryMB
			chosen = append(chosen, o)
		}
	}
	return chosen, soon <= g.roomMB
}

// enter sends the leavers to sleep and, if the room is free already, wakes or loads m.
func (g *Group) enter(m *Member, leavers []*Member) bool {
	for _, o := range leavers {
		if o.busy() && m.state == off { // a load takes too long to pause for
			o.state = leaving
			continue
		}
		if o.busy() {
			o.counts.pauses++
			g.queue = append(g.queue, &turn{member: o, came: time.Now()})
		}
		g.sleep(o)
	}
	held := m.MemoryMB
	for _, o := range g.members {
		if o.state != off && o.state != asleep {
			held += o.MemoryMB
		}
	}
	if held > g.roomMB {
		return false
	}
	if m.state == off {
		g.load(m)
	} else {
		g.wake(m)
	}
	return true
}

// loadInTheWay says whether m has no room until others have loaded from disk, which takes minutes.
func (g *Group) loadInTheWay(m *Member) bool {
	held := m.MemoryMB
	for _, o := range g.members {
		if o.state == loading {
			held += o.MemoryMB
		}
	}
	return held > g.roomMB
}

func (g *Group) sleep(m *Member) {
	g.change(m, sleeping, asleep, func(s *server) error { return s.setSleeping(true, stuckAfter) })
}

func (g *Group) wake(m *Member) {
	m.counts.wakes++
	g.change(m, waking, awake, func(s *server) error { return s.setSleeping(false, stuckAfter) })
}

// load starts the member's vLLM. Whenever that server ends, the member gets a new turn to load.
func (g *Group) load(m *Member) {
	m.state = loading
	s, err := launch(m.Command, m.WarmUp)
	if err != nil {
		log.Printf("%s: %v", m.Name, err)
		go g.lost(m)
		return
	}
	m.server = s
	if m.MemoryMB == 0 { // it has the GPU to itself
		g.change(m, loading, awake, (*server).comeUp)
	} else {
		g.change(m, loading, asleep, func(s *server) error {
			if err := s.comeUp(); err != nil {
				return err
			}
			return s.setSleeping(true, firstLimit) // the first sleep is slow, so no user meets it
		})
	}
	go func() {
		g.watch(m, s)
		g.lost(m)
	}()
}

// change takes m through the state `during` to `after`. A server that fails on the way is killed, so that it holds no
// GPU memory.
func (g *Group) change(m *Member, during, after state, step func(*server) error) {
	s, began := m.server, time.Now()
	m.state = during
	go func() {
		err := step(s)
		g.mu.Lock()
		defer g.mu.Unlock()
		took := time.Since(began)
		if err != nil {
			log.Printf("%s: %s failed after %.1f s: %v", m.Name, during, took.Seconds(), err)
			s.kill()
			return
		}
		if m.server != s {
			return
		}
		log.Printf("%s: %s after %.2f s", m.Name, after, took.Seconds())
		m.state, m.used, m.failures = after, time.Now(), 0
		switch during {
		case sleeping:
			m.slept = took
		case waking:
			m.woke, m.turnFrom = took, time.Now()
			if m.busy() {
				m.turnFrom = time.Time{}
				go g.awaitProgress(m, s, began)
			}
		}
		g.plan()
	}()
}

// awaitProgress begins the turn of a member when its paused requests go on: vLLM first computes their context again.
func (g *Group) awaitProgress(m *Member, s *server, began time.Time) {
	for before := s.produced(); ; time.Sleep(100 * time.Millisecond) {
		goesOn := s.produced() != before
		g.mu.Lock()
		if goesOn || !m.busy() || s.ended() {
			m.woke, m.turnFrom = time.Since(began), time.Now()
			g.plan()
			g.mu.Unlock()
			return
		}
		g.mu.Unlock()
	}
}

// watch returns when the server has ended. When an awake server has requests but makes no progress, it first gives up
// the waiting ones, so that another copy can answer them, and later ends the server.
func (g *Group) watch(m *Member, s *server) {
	var page string
	changed, tested := time.Now(), false
	for !s.ended() {
		g.mu.Lock()
		works := s.requests > 0 && (m.state == awake || m.state == leaving) || s.stuck.Err() != nil
		g.mu.Unlock()
		if !works {
			changed, tested = time.Now(), false
		} else if now := s.metrics(ofEngine); now != page && now != "" {
			page, changed, tested = now, time.Now(), false
		}
		silent := time.Since(changed)
		if silent > testAfter && !tested {
			tested = true
			go s.warm(stuckAfter) // progress, if the server only waits for a slow client
		}
		g.setStuck(m, s, silent > giveUpAfter)
		if silent > stuckAfter {
			g.mu.Lock()
			log.Printf("%s: requests without progress for %s", m.Name, stuckAfter)
			m.counts.frozen++
			g.mu.Unlock()
			s.kill()
			<-s.done
		}
		select {
		case <-s.done:
		case <-time.After(time.Second):
		}
	}
}

func (g *Group) setStuck(m *Member, s *server, stuck bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch was := s.stuck.Err() != nil; {
	case stuck && !was:
		log.Printf("%s: no progress for %s, waiting requests are given up", m.Name, giveUpAfter)
		s.giveUp()
		g.plan()
	case was && !stuck:
		log.Printf("%s: makes progress again", m.Name)
		s.stuck, s.giveUp = context.WithCancel(context.Background())
	}
}

// lost gives a member without a server a new turn to load, later after each failure.
func (g *Group) lost(m *Member) {
	g.mu.Lock()
	defer g.mu.Unlock()
	m.state, m.server = off, nil
	if m.retired {
		g.members = slices.DeleteFunc(g.members, func(other *Member) bool { return other == m })
		g.plan()
		return
	}
	m.counts.ended++
	pause := min(time.Second<<m.failures, time.Minute)
	m.failures = min(m.failures+1, 6)
	time.AfterFunc(pause, func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		g.queue = append(g.queue, &turn{member: m, came: time.Now()})
		g.plan()
	})
	g.plan()
}
