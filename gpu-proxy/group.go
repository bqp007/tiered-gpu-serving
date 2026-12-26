package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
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
	errNotFree  = errors.New("no free room on the GPU now: ask another copy")
	errNoRoom   = errors.New("no room within the wait limit")
)

// loadPatience is how long a load waits for idle models to leave. After that, busy ones let it in too.
const loadPatience = time.Minute

// quietAfter is how long no second copy had a request when main copies wake without one. Until then, a second copy may
// still stand in for its main copy.
const quietAfter = 15 * time.Second

// Group decides which models are awake. All fields, and those of its members, belong to mu.
type Group struct {
	mu      sync.Mutex
	roomMB  int
	members []*Member
	keys    map[string][]string
	queue   []*turn // oldest first
	alarm   *time.Timer
	stopped bool // a changed file has no effect any more
}

// Member is one deployment's copy on this GPU.
type Member struct {
	MemberConfig
	state    state
	server   *server       // nil when off
	retired  bool          // no longer in the settings; stays until its requests have ended
	used     time.Time     // when its last request came, or ended
	stayFrom time.Time     // its stay on the GPU counts from here; zero: its paused requests do not go on yet
	slept    time.Duration // how long its last sleep took
	woke     time.Duration // and its last wake, until its paused requests went on
	backoff  time.Duration // before its next load, longer after each failure, until it is awake
	counts   counts
}

// turn is a request that waits for an awake member, or a member that needs the GPU itself: to load, or to go on with
// its paused requests.
type turn struct {
	member *Member
	came   time.Time
	result chan error // of a request
	ifFree bool       // only if no busy member has to pause for it, and no other member waits before it

	// Set when a request is let in: the server to ask, and what ends when that server freezes.
	server *server
	frozen context.Context
}

func (m *Member) busy() bool   { return m.server != nil && m.server.requests > 0 }
func (m *Member) paused() bool { return (m.state == asleep || m.state == sleeping) && m.busy() }

// full says whether a new request would wait too long inside vLLM. In a sleep group, requests also wait during a pause,
// so there it is never true.
func (m *Member) full() bool {
	return m.Alone && m.server != nil && m.server.wait > seconds(m.WaitS)
}

// stayLeft is how long a busy member stays awake at least: as long as its sleep and its wake take, counted from the
// moment its requests go on. So every answer advances with each stay, and the GPU works at least half of the time.
func (m *Member) stayLeft(now time.Time) time.Duration {
	if m.stayFrom.IsZero() {
		return time.Minute // its first progress ends this
	}
	return m.slept + m.woke - now.Sub(m.stayFrom)
}

// Apply loads new members, lets those that left end their requests, and does both for a changed command. The others go
// on.
func (g *Group) Apply(settings Settings) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.stopped {
		g.apply(settings)
	}
}

func (g *Group) apply(settings Settings) {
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
			time.AfterFunc(seconds(m.RestartLimitS), m.server.kill)
		} else {
			m.server.kill()
		}
	}
	g.roomMB, g.members, g.keys = settings.RoomMB, members, settings.Keys
	g.plan()
}

// Stop returns when no server is left: all members leave, each within its restart limit.
func (g *Group) Stop() {
	g.mu.Lock()
	g.apply(Settings{RoomMB: g.roomMB, Keys: g.keys})
	g.stopped = true
	g.mu.Unlock()
	for left := true; left; time.Sleep(50 * time.Millisecond) {
		g.mu.Lock()
		left = len(g.members) > 0
		g.mu.Unlock()
	}
}

// WithKey returns the member that a request is for. A new version comes before the old one, which only ends its answers.
func (g *Group) WithKey(key string) *Member {
	sum := sha256.Sum256([]byte(key))
	sent := hex.EncodeToString(sum[:])
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, m := range g.members {
		if slices.Contains(g.keys[m.Name], sent) {
			return m
		}
	}
	return nil
}

// Ready says whether requests can reach the member soon. Without a name, it says so of all members. With ifFree, a full
// member is not ready.
func (g *Group) Ready(name string, ifFree bool) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	found := false
	for _, m := range g.members {
		if m.retired || name != "" && m.Name != name {
			continue
		}
		found = true
		if g.outOfReach(m) != nil || ifFree && m.full() {
			return false
		}
	}
	return found
}

// Enter returns when the member is awake. The request may pause later, but it keeps its server until Leave.
func (g *Group) Enter(ctx context.Context, m *Member, ifFree bool) (*turn, error) {
	t := &turn{member: m, came: time.Now(), result: make(chan error, 1), ifFree: ifFree}
	g.mu.Lock()
	m.used = t.came
	if m.full() {
		m.counts.waited(0, errNoRoom)
		g.mu.Unlock()
		return nil, errNoRoom
	}
	if m.server != nil {
		m.server.wait += m.server.each // until vLLM counts it
	}
	g.queue = append(g.queue, t)
	g.plan()
	g.mu.Unlock()

	ctx, cancel := context.WithTimeoutCause(ctx, seconds(m.WaitS), errNoRoom)
	defer cancel()
	var err error
	select {
	case err = <-t.result:
		g.mu.Lock()
	case <-ctx.Done():
		g.mu.Lock()
		if g.drop(t) {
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

// drop takes a turn out of the queue, and says whether it was still there.
func (g *Group) drop(t *turn) bool {
	i := slices.Index(g.queue, t)
	if i < 0 {
		return false
	}
	g.queue = slices.Delete(g.queue, i, i+1)
	return true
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
	now := time.Now() // read once: a stay that ends between two readings would set no alarm
	next := time.Hour
	var first *turn // the oldest that waits for room
	for _, t := range slices.Clone(g.queue) {
		m, load := t.member, t.member.state == off
		if m.state != asleep && !load || g.loadInTheWay(m) {
			continue
		}
		if left := loadPatience - now.Sub(t.came); load && left > 0 {
			next = min(next, left)
			continue
		}
		sleepers, enough := g.mustSleep(m, func(o *Member) bool { return load || !o.busy() || o.stayLeft(now) <= 0 })
		behind := first != nil && first.member != m
		if t.ifFree && (behind || !enough || slices.ContainsFunc(sleepers, (*Member).busy)) {
			t.result <- errNotFree
			g.drop(t)
			continue
		}
		if first != nil || enough && g.giveRoom(m, sleepers) {
			continue
		}
		first = t
		if enough {
			continue // the room comes when the sleepers sleep
		}
		for _, o := range g.members {
			if left := o.stayLeft(now); o.state == awake && o.busy() && left > 0 {
				next = min(next, left)
			}
		}
	}
	if first == nil && !slices.ContainsFunc(g.members, (*Member).paused) {
		for _, t := range g.queue { // loads take the room that nobody else needs now, side by side
			if t.member.state != off {
				continue
			}
			sleepers, enough := g.mustSleep(t.member, func(o *Member) bool { return !o.busy() })
			if enough && !g.giveRoom(t.member, sleepers) {
				break
			}
		}
	}
	g.settle() // for the states that changed here
	if len(g.queue) == 0 {
		next = min(next, g.wakeMainCopies(now))
	}
	if g.alarm != nil {
		g.alarm.Stop()
	}
	g.alarm = time.AfterFunc(next, func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		g.plan()
	})
}

// wakeMainCopies uses the room that nobody waits for. The router asks a main copy first, so it wakes before its next
// request, in free room or in that of idle second copies. The most recently used one comes first, then the largest, whose
// wake is the slowest. While second copies are in use, or a member has to load, the room stays free for them. Returns the
// time until the second copies are quiet.
func (g *Group) wakeMainCopies(now time.Time) time.Duration {
	var mains []*Member
	var left time.Duration
	for _, m := range g.members {
		if !m.Main && m.busy() || m.state == off {
			return time.Hour // the end of its request, or its load, is a change
		}
		if !m.Main {
			left = max(left, quietAfter-now.Sub(m.used))
		} else if m.state == asleep && !m.retired {
			mains = append(mains, m)
		}
	}
	if left > 0 {
		return left
	}
	slices.SortFunc(mains, func(a, b *Member) int {
		return cmp.Or(b.used.Compare(a.used), cmp.Compare(b.MemoryMB, a.MemoryMB))
	})
	for _, m := range mains {
		sleepers, enough := g.mustSleep(m, func(o *Member) bool { return !o.Main })
		if enough && !g.giveRoom(m, sleepers) {
			break // the room comes when the sleepers sleep
		}
	}
	return time.Hour
}

// settle ends the turns that have nothing to wait for: the member is awake, or cannot be soon.
func (g *Group) settle() {
	g.queue = slices.DeleteFunc(g.queue, func(t *turn) bool {
		m := t.member
		if t.result == nil {
			return m.state == off && m.retired || m.state != off && !m.paused()
		}
		err := g.outOfReach(m)
		if err == nil && t.ifFree && m.state == sleeping {
			err = errNotFree // another member takes its room
		}
		if err == nil {
			if m.state != awake {
				return false
			}
			m.server.requests++
			t.server, t.frozen = m.server, m.server.frozen
		}
		t.result <- err
		return true
	})
}

// outOfReach says why requests cannot reach m soon, if so.
func (g *Group) outOfReach(m *Member) error {
	switch {
	case m.retired, m.state == off, m.state == loading, m.state == leaving, m.state == asleep && g.loadInTheWay(m):
		return errNotReady
	case m.state == asleep && slices.ContainsFunc(g.members, func(o *Member) bool { return o.state == leaving }):
		return errNotReady // a load has the next turn, as soon as the last answer of the leaving member ends
	case m.server.frozen.Err() != nil:
		return errFrozen
	}
	return nil
}

// mustSleep returns the members that must sleep so that m fits, of those that `may`, and whether that is enough: idle
// ones first, the longest unused first.
func (g *Group) mustSleep(m *Member, may func(*Member) bool) (chosen []*Member, enough bool) {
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

// giveRoom sends the sleepers to sleep and, if the room is free already, wakes or loads m.
func (g *Group) giveRoom(m *Member, sleepers []*Member) bool {
	for _, o := range sleepers {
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
	g.change(m, sleeping, asleep, func(s *server) error { return s.setSleeping(true, killAfter) })
}

func (g *Group) wake(m *Member) {
	m.counts.wakes++
	g.change(m, waking, awake, func(s *server) error { return s.setSleeping(false, killAfter) })
}

// load starts the member's vLLM. Whenever that server ends, the member gets a new turn to load.
func (g *Group) load(m *Member) {
	m.state = loading
	s, err := launch(m.MemberConfig)
	if err != nil {
		log.Printf("%s: %v", m.Name, err)
		go g.lost(m)
		return
	}
	m.server = s
	limit := seconds(m.StartS)
	if m.Alone {
		g.change(m, loading, awake, func(s *server) error { return s.comeUp(limit) })
	} else {
		g.change(m, loading, asleep, func(s *server) error {
			if err := s.comeUp(limit); err != nil {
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
		m.state = after
		if after == awake {
			m.backoff = 0
		}
		switch during {
		case sleeping:
			m.slept = took
		case waking:
			m.woke, m.stayFrom = took, time.Now()
			if m.busy() {
				m.stayFrom = time.Time{}
				go g.awaitProgress(m, s, began)
			}
		}
		g.plan()
	}()
}

// awaitProgress begins the stay of a member when its paused requests go on: vLLM first computes their context again.
func (g *Group) awaitProgress(m *Member, s *server, began time.Time) {
	for before := s.produced(); ; time.Sleep(100 * time.Millisecond) {
		goesOn := s.produced() != before
		g.mu.Lock()
		if goesOn || !m.busy() || s.ended() {
			m.woke, m.stayFrom = time.Since(began), time.Now()
			g.plan()
			g.mu.Unlock()
			return
		}
		g.mu.Unlock()
	}
}

// watch returns when the server has ended. When an awake server has requests but makes no progress, it first gives up
// the waiting ones, so that another copy can answer them. It ends the server later, or now if others need its room.
func (g *Group) watch(m *Member, s *server) {
	var page string
	var queue backlog
	changed, tested := time.Now(), false
	for !s.ended() {
		g.mu.Lock()
		owesProgress := s.requests > 0 && (m.state == awake || m.state == leaving) || s.frozen.Err() != nil
		if !owesProgress {
			s.wait, s.each = 0, 0
		}
		g.mu.Unlock()
		if !owesProgress {
			changed, tested = time.Now(), false
		} else if now := s.metrics(ofEngine); now != "" {
			if now != page {
				page, changed, tested = now, time.Now(), false
			}
			g.mu.Lock()
			s.wait, s.each = queue.look(now)
			g.mu.Unlock()
		}
		silent := time.Since(changed)
		if silent > testAfter && !tested {
			tested = true
			go s.warm(killAfter) // progress, if the server only waits for a slow client
		}
		g.setFrozen(m, s, silent > frozenAfter)
		if silent > killAfter || silent > frozenAfter && g.othersWait(m) {
			g.mu.Lock()
			log.Printf("%s: requests without progress for %.0f s", m.Name, silent.Seconds())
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

// othersWait says whether requests for other members wait for room.
func (g *Group) othersWait(m *Member) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return slices.ContainsFunc(g.queue, func(t *turn) bool { return t.member != m && t.member.state == asleep })
}

func (g *Group) setFrozen(m *Member, s *server, frozen bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch was := s.frozen.Err() != nil; {
	case frozen && !was:
		log.Printf("%s: no progress for %s, waiting requests are given up", m.Name, frozenAfter)
		s.giveUp()
		g.plan()
	case was && !frozen:
		log.Printf("%s: makes progress again", m.Name)
		s.frozen, s.giveUp = context.WithCancel(context.Background())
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
	m.backoff = min(max(2*m.backoff, time.Second), time.Minute)
	time.AfterFunc(m.backoff, func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		g.queue = append(g.queue, &turn{member: m, came: time.Now()})
		g.plan()
	})
	g.plan()
}
