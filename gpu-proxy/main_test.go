package main

// Four failures that gpu-proxy/tests/test_tgs_gpu.py cannot see in the running program: two need an exact moment, some
// microseconds long, one shows only in the memory, and one after an hour.

import (
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"runtime"
	"strings"
	"testing"
	"testing/synctest"
	"time"
	"weak"
)

func TestABusyMemberLeavesWhenItsStayEndsDuringAPlan(t *testing.T) {
	log.SetOutput(io.Discard) // no server answers the call to sleep
	defer log.SetOutput(os.Stderr)
	groups := make([]*Group, 2000)
	for i := range groups {
		busy := &Member{MemberConfig: MemberConfig{MemoryMB: 1}, state: awake, server: endedServer(), slept: time.Second}
		busy.server.inside = []*turn{{}}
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

func TestAnAnswerIsWholeWhenItBeginsBeforeTheEndOfTheRequestIsRead(t *testing.T) {
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: the first part\n\n")
		w.(http.Flusher).Flush()
		time.Sleep(200 * time.Millisecond)
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer model.Close()
	target, err := url.Parse(model.URL)
	if err != nil {
		t.Fatal(err)
	}
	s := endedServer()
	s.proxy = httputil.ReverseProxy{Rewrite: func(r *httputil.ProxyRequest) { r.SetURL(target) }, FlushInterval: -1}
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Body = &lateEnd{ReadCloser: r.Body}
		s.serve(w, r, s.frozen, context.Background())
	}))
	defer router.Close()

	answer, err := http.Post(router.URL, "application/json", strings.NewReader(`{"prompt": "hello"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer answer.Body.Close()
	text, err := io.ReadAll(answer.Body)
	if err != nil || !strings.HasSuffix(string(text), "[DONE]\n\n") {
		t.Errorf("the answer is cut after %q: %v", text, err)
	}
}

// lateEnd gives the content of a request at once, and says only 100 ms later that nothing follows.
type lateEnd struct {
	io.ReadCloser
	read bool
}

func (b *lateEnd) Read(p []byte) (int, error) {
	if b.read {
		time.Sleep(100 * time.Millisecond)
	}
	n, err := b.ReadCloser.Read(p)
	b.read = err == io.EOF
	return n, err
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
	request := httptest.NewRequestWithContext(ctx, "POST", "/v1/completions", nil)
	s.serve(httptest.NewRecorder(), request, s.frozen, context.Background())
	for end := time.Now().Add(2 * time.Second); kept.Value() != nil; runtime.GC() {
		if time.Now().After(end) {
			t.Fatal("the server keeps the request")
		}
	}
	runtime.KeepAlive(s)
}

func TestTheWaitInAFullCopyFollowsTheAnswersOfTheLastMinute(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var queue backlog
		var wait, each time.Duration
		ended, ranS := 0, 0
		answer := func(perSecond, eachRan int, during time.Duration) {
			for end := time.Now().Add(during); time.Now().Before(end); time.Sleep(time.Second) {
				ended, ranS = ended+perSecond, ranS+perSecond*eachRan
				wait, each = queue.look(fmt.Sprintf("vllm:num_requests_running{} 8\nvllm:num_requests_waiting{} 20\n"+
					"vllm:request_inference_time_seconds_count{} %d\nvllm:request_inference_time_seconds_sum{} %d\n", ended, ranS))
			}
		}
		answer(0, 0, time.Hour)
		if wait != 0 {
			t.Errorf("no answer has ended yet: %v", wait)
		}
		answer(4, 2, time.Hour)
		if wait != 5*time.Second || each != 250*time.Millisecond {
			t.Errorf("20 wait, and 8 run for 2 s each: %v, and %v for each one more", wait, each)
		}
		answer(1, 8, 2*time.Minute)
		if wait != 20*time.Second {
			t.Errorf("20 wait, and 8 run for 8 s each: %v", wait)
		}
		answer(0, 0, 2*time.Minute)
		if wait != 20*time.Second {
			t.Errorf("no answer ended in the last minute, so those before it count: %v", wait)
		}
	})
}
