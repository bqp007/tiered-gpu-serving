package main

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"slices"
	"strings"
	"syscall"
	"time"
)

const (
	startLimit = 15 * time.Minute
	firstLimit = time.Minute      // for the warm-up request and for the first sleep
	stuckAfter = 10 * time.Second // for a sleep, a wake, and requests without progress: the server is killed

	// Without progress for so long, a server gets a test request, and then its waiting requests are given up.
	testAfter   = 2 * time.Second
	giveUpAfter = 4 * time.Second
)

// vLLM's answer to a sleep that moved everything, when another server on the GPU took memory in the meantime: vLLM
// compares the free memory of the whole GPU before and after. A second call finds nothing to move, and succeeds.
const misread = "Memory usage increased after sleeping"

var errStuck = errors.New("the server makes no progress")

// server is one vLLM server with its engine processes.
type server struct {
	id     int
	url    *url.URL
	key    string // of vLLM's own --api-key, if it has one
	warmUp WarmUp
	proxy  httputil.ReverseProxy
	done   chan struct{} // closed when all its processes have ended

	// Group.mu guards these.
	requests int             // in progress
	stuck    context.Context // ends when the server makes no progress; a new one follows when it does again
	giveUp   context.CancelFunc
}

func launch(command []string, warmUp WarmUp) (*server, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(command[0], slices.Concat(command[1:], []string{"--host", "127.0.0.1", "--port", port})...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // the engine processes end with it
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	target := &url.URL{Scheme: "http", Host: "127.0.0.1:" + port}
	s := &server{
		id:     cmd.Process.Pid,
		url:    target,
		warmUp: warmUp,
		done:   make(chan struct{}),
		proxy: httputil.ReverseProxy{
			Rewrite:       func(r *httputil.ProxyRequest) { r.SetURL(target) },
			FlushInterval: -1, // each token at once
			// vLLM closes an idle connection after 5 s. We do it earlier, so that no request meets a closed one.
			Transport: &http.Transport{MaxIdleConnsPerHost: 256, IdleConnTimeout: time.Second},
			ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
				http.Error(w, cmp.Or(context.Cause(r.Context()), err).Error(), http.StatusBadGateway)
			},
		},
	}
	s.stuck, s.giveUp = context.WithCancel(context.Background())
	if i := slices.Index(command, "--api-key"); i >= 0 {
		s.key = command[i+1]
	}
	go func() {
		log.Printf("process %d ended: %v", s.id, cmd.Wait())
		for syscall.Kill(-s.id, syscall.SIGKILL) == nil { // engine processes outlive a killed server
			time.Sleep(50 * time.Millisecond)
		}
		close(s.done)
	}()
	return s, nil
}

// serve passes a request on. Until its answer has begun, the request fails when the server gets stuck, so that the
// router can ask the second copy.
func (s *server) serve(w http.ResponseWriter, r *http.Request, stuck context.Context) {
	ctx, cancel := context.WithCancelCause(r.Context())
	defer cancel(nil)
	hasBegun := context.AfterFunc(stuck, func() { cancel(errStuck) })
	proxy := s.proxy
	proxy.ModifyResponse = func(answer *http.Response) error {
		if err := awaitFirstPart(answer); err != nil {
			return err
		}
		if !hasBegun() {
			return errStuck
		}
		return nil
	}
	proxy.ServeHTTP(w, r.WithContext(ctx))
}

const failedStream = `data: {"error"` // the first part, when vLLM's engine fails before the first token

// awaitFirstPart holds the status of a stream back until the answer has begun: vLLM sends the 200 before the first
// token. If it fails in between, the client gets 502, and the router can still ask the second copy.
func awaitFirstPart(answer *http.Response) error {
	if !strings.HasPrefix(answer.Header.Get("Content-Type"), "text/event-stream") {
		return nil
	}
	body := bufio.NewReader(answer.Body)
	first, err := body.Peek(len(failedStream))
	if err != nil && err != io.EOF {
		return err
	}
	if string(first) == failedStream {
		return errors.New("vLLM failed before the first part of the answer")
	}
	answer.Body = struct {
		io.Reader
		io.Closer
	}{body, answer.Body}
	return nil
}

func freePort() (string, error) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	defer listener.Close()
	_, port, err := net.SplitHostPort(listener.Addr().String())
	return port, err
}

func (s *server) kill() {
	if !s.ended() {
		syscall.Kill(-s.id, syscall.SIGKILL)
	}
}

func (s *server) ended() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

// comeUp waits until vLLM answers, and sends the warm-up request: the first request is slow, so no user meets it.
func (s *server) comeUp() error {
	for deadline := time.Now().Add(startLimit); ; time.Sleep(200 * time.Millisecond) {
		if _, err := s.call("GET", "/health", nil, 5*time.Second); err == nil {
			break
		}
		if s.ended() || time.Now().After(deadline) {
			return errors.New("vLLM did not start")
		}
	}
	if err := s.warm(firstLimit); err != nil {
		return fmt.Errorf("warm-up request: %w", err)
	}
	return nil
}

func (s *server) warm(limit time.Duration) error {
	_, err := s.call("POST", s.warmUp.Path, s.warmUp.Body, limit)
	return err
}

// setSleeping moves the weights to system RAM, or back. vLLM keeps the requests in progress, and goes on with them after
// the wake.
func (s *server) setSleeping(sleeping bool, limit time.Duration) error {
	path := "/wake_up"
	if sleeping {
		path = "/sleep?level=1&mode=keep"
	}
	_, err := s.call("POST", path, nil, limit)
	for began := time.Now(); err != nil && strings.Contains(err.Error(), misread) && time.Since(began) < limit; {
		_, err = s.call("POST", path, nil, limit)
	}
	if err != nil {
		return err
	}
	answer, err := s.call("GET", "/is_sleeping", nil, limit)
	if err != nil {
		return err
	}
	var is struct {
		Sleeping bool `json:"is_sleeping"`
	}
	if err := json.Unmarshal(answer, &is); err != nil || is.Sleeping != sleeping {
		return fmt.Errorf("%s did not work: %s", path, answer)
	}
	return nil
}

// ofEngine is in the metrics that change only when vLLM's engine works. Others also change when a request arrives, even
// if the engine is dead.
const ofEngine = `engine="`

// metrics returns vLLM's metrics that contain `label`.
func (s *server) metrics(label string) string {
	page, _ := s.call("GET", "/metrics", nil, 2*time.Second) // while it starts there are none
	var lines strings.Builder
	for line := range strings.Lines(string(page)) {
		if strings.HasPrefix(line, "vllm:") && strings.Contains(line, label) {
			lines.WriteString(line)
		}
	}
	return lines.String()
}

// produced changes when a request gets its next token or ends.
func (s *server) produced() string {
	var lines strings.Builder
	for line := range strings.Lines(s.metrics(ofEngine)) {
		if strings.HasPrefix(line, "vllm:generation_tokens_total") || strings.HasPrefix(line, "vllm:request_success_total") {
			lines.WriteString(line)
		}
	}
	return lines.String()
}

func (s *server) call(method, path string, body []byte, limit time.Duration) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), limit)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, method, s.url.String()+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Authorization", "Bearer "+s.key)
	answer, err := http.DefaultClient.Do(request)
	if err != nil {
		return nil, err
	}
	defer answer.Body.Close()
	text, err := io.ReadAll(answer.Body)
	if err == nil && answer.StatusCode != http.StatusOK {
		err = fmt.Errorf("%s: %s %.200s", path, answer.Status, text)
	}
	return text, err
}
