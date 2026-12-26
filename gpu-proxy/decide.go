package main

import (
	"cmp"
	"slices"
	"time"
)

// loadPatience is how long a load waits for idle models to leave. After that, busy ones let it in too.
const loadPatience = time.Minute

// quietAfter is how long no second copy had a request when main copies wake without one. Until then, a second copy may
// still stand in for its main copy.
const quietAfter = 15 * time.Second

// step is one thing to do, for Group.carryOut.
type step struct {
	do     action
	member *Member
	turn   *turn // of a request
	err    error // why it is not let in
}

type action string

const (
	endTurn action = "end the turn" // of a request: let it in, or refuse it
	sleep   action = "sleep"
	pause   action = "pause" // sleep with requests in progress; its turn wakes it again
	leave   action = "leave"
	wake    action = "wake"
	load    action = "load"
)

// view is the group at one moment. The rules read nothing else: no server, and no clock. They change the view with each
// step, so that the next rule sees its effect. The queue that is left is the group's new queue.
type view struct {
	now    time.Time
	roomMB int
	seats  []*seat
	of     map[*Member]*seat // also of a member that is gone, but still has a turn
	queue  []*turn           // oldest first
	steps  []step
}

// seat is a member in the view.
type seat struct {
	MemberConfig
	member   *Member
	state    state
	requests int  // in progress
	frozen   bool // its server
	retired  bool
	used     time.Time
	stayFrom time.Time
	swap     time.Duration // how long its last sleep and wake took
}

func (s *seat) busy() bool   { return s.requests > 0 }
func (s *seat) paused() bool { return (s.state == asleep || s.state == sleeping) && s.busy() }

// stayLeft is how long a busy member stays awake at least: as long as its sleep and its wake take, counted from the
// moment its requests go on. So every answer advances with each stay, and the GPU works at least half of the time.
func (v *view) stayLeft(s *seat) time.Duration {
	if s.stayFrom.IsZero() {
		return time.Minute // its first progress ends this
	}
	return s.swap - v.now.Sub(s.stayFrom)
}

// decide lets requests in and gives the GPU to the oldest turn. Returns the steps, and the time until the next decision
// if nothing changes before.
//
// Requests for an awake member come first, so a wake serves all who waited for it. After that, while the oldest turn
// waits for room, no younger one may take room: so each turn comes, however busy the awake members are.
func (v *view) decide() ([]step, time.Duration) {
	v.settle()
	for _, s := range v.seats {
		if s.state == leaving && !s.busy() {
			v.sleep(s)
		}
	}
	someoneWaits, next := v.takeTurns()
	if !someoneWaits && !slices.ContainsFunc(v.seats, (*seat).paused) {
		v.loadSideBySide()
	}
	v.settle() // for the states that changed here
	if len(v.queue) == 0 {
		next = min(next, v.wakeMainCopies())
	}
	return v.steps, next
}

// takeTurns gives the room to one turn after the other. Says whether one waits for room now, and when a later decision
// can change that.
func (v *view) takeTurns() (someoneWaits bool, next time.Duration) {
	next = time.Hour
	var first *seat // of the oldest turn that waits for room
	for _, t := range slices.Clone(v.queue) {
		s := v.of[t.member]
		fromDisk := s.state == off
		if s.state != asleep && !fromDisk || v.loadInTheWay(s) {
			continue
		}
		if left := loadPatience - v.now.Sub(t.came); fromDisk && left > 0 {
			next = min(next, left)
			continue
		}
		sleepers, enough := v.mustSleep(s, func(o *seat) bool { return fromDisk || !o.busy() || v.stayLeft(o) <= 0 })
		behind := first != nil && first != s
		if t.ifFree && (behind || !enough || slices.ContainsFunc(sleepers, (*seat).busy)) {
			v.queue = slices.DeleteFunc(v.queue, func(other *turn) bool { return other == t })
			v.end(t, errNotFree)
			continue
		}
		if first != nil || enough && v.giveRoom(s, sleepers) {
			continue
		}
		first = s
		if enough {
			continue // the room comes when the sleepers sleep
		}
		for _, o := range v.seats {
			if o.state == awake && o.busy() && v.stayLeft(o) > 0 {
				next = min(next, v.stayLeft(o))
			}
		}
	}
	return first != nil, next
}

// loadSideBySide gives the loads the room that nobody else needs now.
func (v *view) loadSideBySide() {
	for _, t := range v.queue {
		s := v.of[t.member]
		if s.state != off {
			continue
		}
		sleepers, enough := v.mustSleep(s, func(o *seat) bool { return !o.busy() })
		if enough && !v.giveRoom(s, sleepers) {
			return
		}
	}
}

// wakeMainCopies uses the room that nobody waits for. The router asks a main copy first, so it wakes before its next
// request, in free room or in that of idle second copies. The most recently used one comes first, then the largest, whose
// wake is the slowest. While second copies are in use, or a member has to load, the room stays free for them. Returns the
// time until the second copies are quiet.
func (v *view) wakeMainCopies() time.Duration {
	var mains []*seat
	var left time.Duration
	for _, s := range v.seats {
		if !s.Main && s.busy() || s.state == off {
			return time.Hour // the end of its request, or its load, is a change
		}
		if !s.Main {
			left = max(left, quietAfter-v.now.Sub(s.used))
		} else if s.state == asleep && !s.retired {
			mains = append(mains, s)
		}
	}
	if left > 0 {
		return left
	}
	slices.SortFunc(mains, func(a, b *seat) int {
		return cmp.Or(b.used.Compare(a.used), cmp.Compare(b.MemoryMB, a.MemoryMB))
	})
	for _, s := range mains {
		sleepers, enough := v.mustSleep(s, func(o *seat) bool { return !o.Main })
		if enough && !v.giveRoom(s, sleepers) {
			break // the room comes when the sleepers sleep
		}
	}
	return time.Hour
}

// settle ends the turns that have nothing to wait for: the member is awake, or cannot be soon.
func (v *view) settle() {
	v.queue = slices.DeleteFunc(v.queue, func(t *turn) bool {
		s := v.of[t.member]
		if t.result == nil {
			return s.state == off && s.retired || s.state != off && !s.paused()
		}
		err := v.outOfReach(s)
		if err == nil && t.ifFree && s.state == sleeping {
			err = errNotFree // another member takes its room
		}
		if err == nil && s.state != awake {
			return false
		}
		if err == nil {
			s.requests++
		}
		v.end(t, err)
		return true
	})
}

// outOfReach says why requests cannot reach s soon, if so.
func (v *view) outOfReach(s *seat) error {
	switch {
	case s.retired, s.state == off, s.state == loading, s.state == leaving, s.state == asleep && v.loadInTheWay(s):
		return errNotReady
	case s.state == asleep && slices.ContainsFunc(v.seats, func(o *seat) bool { return o.state == leaving }):
		return errNotReady // a load has the next turn, as soon as the last answer of the leaving member ends
	case s.frozen:
		return errFrozen
	}
	return nil
}

// mustSleep returns the members that must sleep so that s fits, of those that `may`, and whether that is enough: idle
// ones first, the longest unused first.
func (v *view) mustSleep(s *seat, may func(*seat) bool) (chosen []*seat, enough bool) {
	soon := s.MemoryMB // when all that are on their way have arrived
	var candidates []*seat
	for _, o := range v.seats {
		if o.state == awake || o.state == loading || o.state == waking {
			soon += o.MemoryMB
		}
		if o.state == awake && may(o) {
			candidates = append(candidates, o)
		}
	}
	slices.SortFunc(candidates, func(a, b *seat) int {
		return cmp.Or(cmp.Compare(min(a.requests, 1), min(b.requests, 1)), a.used.Compare(b.used))
	})
	for _, o := range candidates {
		if soon > v.roomMB {
			soon -= o.MemoryMB
			chosen = append(chosen, o)
		}
	}
	return chosen, soon <= v.roomMB
}

// giveRoom sends the sleepers to sleep and, if the room is free already, wakes or loads s.
func (v *view) giveRoom(s *seat, sleepers []*seat) bool {
	for _, o := range sleepers {
		if o.busy() && s.state == off { // a load takes too long to pause for
			o.state = leaving
			v.steps = append(v.steps, step{do: leave, member: o.member})
		} else {
			v.sleep(o)
		}
	}
	held := s.MemoryMB
	for _, o := range v.seats {
		if o.state != off && o.state != asleep {
			held += o.MemoryMB
		}
	}
	if held > v.roomMB {
		return false
	}
	if s.state == off {
		s.state = loading
		v.steps = append(v.steps, step{do: load, member: s.member})
	} else {
		s.state = waking
		v.steps = append(v.steps, step{do: wake, member: s.member})
	}
	return true
}

// loadInTheWay says whether s has no room until others have loaded from disk, which takes minutes.
func (v *view) loadInTheWay(s *seat) bool {
	held := s.MemoryMB
	for _, o := range v.seats {
		if o.state == loading {
			held += o.MemoryMB
		}
	}
	return held > v.roomMB
}

// sleep pauses the member's requests, if it has any.
func (v *view) sleep(s *seat) {
	s.state = sleeping
	if !s.busy() {
		v.steps = append(v.steps, step{do: sleep, member: s.member})
		return
	}
	v.queue = append(v.queue, &turn{member: s.member, came: v.now})
	v.steps = append(v.steps, step{do: pause, member: s.member})
}

func (v *view) end(t *turn, err error) {
	v.steps = append(v.steps, step{do: endTurn, member: t.member, turn: t, err: err})
}
