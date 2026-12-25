package main

// Two failures that gpu-proxy/tests/test_tgs_gpu.py cannot see in the running program: one needs a stay that ends within
// some microseconds, the other shows only in the memory.

import (
	"context"
	"io"
	"log"
	"net/http/httptest"
	"net/url"
	"os"
	"runtime"
	"testing"
	"time"
	"weak"
)

func TestABusyMemberLeavesWhenItsStayEndsDuringAPlan(t *testing.T) {
	log.SetOutput(io.Discard) // no server answers the call to sleep
	defer log.SetOutput(os.Stderr)
	groups := make([]*Group, 2000)
	for i := range groups {
		busy := &Member{MemberConfig: MemberConfig{MemoryMB: 1}, state: awake, server: endedServer(), slept: time.Second}
		busy.server.requests = 1
		waiting := &Member{MemberConfig: MemberConfig{MemoryMB: 1}, state: asleep, server: endedServer()}
		g := &Group{roomMB: 1, members: []*Member{busy, waiting}}
		g.queue = []*turn{{member: waiting, came: time.Now(), result: make(chan error, 1)}}
		groups[i] = g

		g.mu.Lock()
		busy.stayFrom = time.Now().Add(time.Duration(i)*5*time.Nanosecond - busy.slept) // it ends in 0 to 10 µs
		g.plan()
		g.mu.Unlock()
	}
	time.Sleep(time.Second)
	missed := 0
	for _, g := range groups {
		g.mu.Lock()
		if g.members[0].state == awake {
			missed++
		}
		g.mu.Unlock()
	}
	if missed > 0 {
		t.Errorf("%d of %d busy members keep the room that another one waits for", missed, len(groups))
	}
}

// endedServer is safe to kill: there is no process.
func endedServer() *server {
	s := &server{url: &url.URL{}, done: make(chan struct{})}
	s.frozen, s.giveUp = context.WithCancel(context.Background())
	close(s.done)
	return s
}

func TestARequestWithoutAnAnswerLeavesNothingInMemory(t *testing.T) {
	s, err := launch(MemberConfig{Name: "member", Command: []string{"true"}}) // it ends, so nothing answers on its port
	if err != nil {
		t.Fatal(err)
	}
	<-s.done
	content := new([1024]byte)
	kept := weak.Make(content)
	ctx := context.WithValue(context.Background(), t, content)
	s.serve(httptest.NewRecorder(), httptest.NewRequestWithContext(ctx, "POST", "/v1/completions", nil), s.frozen)
	for end := time.Now().Add(2 * time.Second); kept.Value() != nil; runtime.GC() {
		if time.Now().After(end) {
			t.Fatal("the server keeps the request")
		}
	}
	runtime.KeepAlive(s)
}
