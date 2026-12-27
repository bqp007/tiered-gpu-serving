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
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	firstLimit = time.Minute // for the warm-up request and for the first sleep

	// A server whose requests make no progress gets a test request, then counts as frozen, and at last is killed.
	testAfter   = 2 * time.Second
	frozenAfter = 4 * time.Second
	killAfter   = 10 * time.Second // also after a sleep or a wake that takes so long

	retryAfter = "5" // seconds: the Retry-After of a request that got 429 or 503 from tgs-gpu
)

// vLLM's answer to a sleep that moved everything, when another server on the GPU took memory in the meantime: vLLM
// compares the free memory of the whole GPU before and after. A second call finds nothing to move, and succeeds.
const misread = "Memory usage increased after sleeping"

var errFrozen = errors.New("the server makes no progress")

// server is one vLLM server with its engine processes.
type server struct {
	id     int
	url    *url.URL
	warmUp WarmUp
	proxy  httputil.ReverseProxy
	client http.Client   // for our own calls
	done   chan struct{} // closed when all its processes have ended

	// Group.mu guards these.
	inside []*turn         // its requests in progress
	wait   time.Duration   // of a new request inside vLLM, before it runs
	each   time.Duration   // how much longer the one after it waits
	frozen context.Context // ends when the server freezes; a new one follows when it goes on
	giveUp context.CancelFunc
}

func launch(member MemberConfig) (*server, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	arguments := slices.Concat(member.Command[1:], []string{"--host", "127.0.0.1", "--port", port})
	cmd := exec.Command(member.Command[0], arguments...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // the engine processes end with it
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	target := &url.URL{Scheme: "http", Host: "127.0.0.1:" + port}
	// vLLM closes a connection after an error, and one that is idle. So each request and each call has its own.
	transport := &http.Transport{DisableKeepAlives: true}
	s := &server{
		id:     cmd.Process.Pid,
		url:    target,
		warmUp: member.WarmUp,
		done:   make(chan struct{}),
		client: http.Client{Transport: transport},
		proxy: httputil.ReverseProxy{
			Rewrite: func(r *httputil.ProxyRequest) {
				r.SetURL(target)
				r.Out.Header.Del("Authorization") // the key is for this program
			},
			FlushInterval: -1, // each token at once
			Transport:     transport,
			ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
				err, status := cmp.Or(context.Cause(r.Context()), err), http.StatusBadGateway
				if errors.Is(err, errNoRoom) {
					status = http.StatusTooManyRequests
					w.Header().Set("Retry-After", retryAfter)
				}
				http.Error(w, err.Error(), status)
			},
		},
	}
	s.frozen, s.giveUp = context.WithCancel(context.Background())
	go func() {
		err := cmd.Wait()
		log.Printf("%s: server ended: %v", member.Name, err)
		for syscall.Kill(-s.id, syscall.SIGKILL) == nil { // engine processes outlive a killed server
			time.Sleep(50 * time.Millisecond)
		}
		close(s.done)
	}()
	return s, nil
}

// serve passes a request on. Until its answer has begun, the request fails when the server freezes, so that the router
// can ask the second copy. And a stream is refused when `late` ends: serve says whether that happened.
func (s *server) serve(w http.ResponseWriter, r *http.Request, frozen, late context.Context) bool {
	// Else Go closes the request when the answer begins. If the proxy has not read the end of the request by then, it
	// closes the connection to vLLM, which cuts the answer.
	http.NewResponseController(w).EnableFullDuplex()
	ctx, cancel := context.WithCancelCause(r.Context())
	defer cancel(nil)
	stop := context.AfterFunc(frozen, func() { cancel(errFrozen) })
	defer stop() // for a request that ends before its answer begins
	proxy := s.proxy
	proxy.ModifyResponse = func(answer *http.Response) error {
		if err := awaitStream(answer, late, cancel); err != nil {
			return err
		}
		if !stop() {
			return errFrozen
		}
		return nil
	}
	proxy.ServeHTTP(w, r.WithContext(ctx))
	return errors.Is(context.Cause(ctx), errNoRoom)
}

// awaitStream returns when a stream has begun. When `late` ends before, `refuse` ends its request: vLLM puts no limit
// on the requests that wait inside it. Another answer has begun already: its status comes when it is complete.
func awaitStream(answer *http.Response, late context.Context, refuse context.CancelCauseFunc) error {
	if !strings.HasPrefix(answer.Header.Get("Content-Type"), "text/event-stream") {
		return nil
	}
	inTime := context.AfterFunc(late, func() { refuse(errNoRoom) })
	err := awaitFirstPart(answer)
	if !inTime() {
		refuse(errNoRoom) // AfterFunc may not have done it yet
		return errNoRoom
	}
	return err
}

const failedStream = `data: {"error"` // the first part, when vLLM's engine fails before the first token

// awaitFirstPart holds the status of a stream back until the answer has begun: vLLM sends the 200 before the first
// token. If it fails in between, the client gets 502, and the router can still ask the second copy.
func awaitFirstPart(answer *http.Response) error {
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
func (s *server) comeUp(limit time.Duration) error {
	for deadline := time.Now().Add(limit); ; time.Sleep(200 * time.Millisecond) {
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

// setSleeping moves the weights to system RAM, or back. vLLM keeps the requests in progress, and goes on with them
// after the wake.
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

// backlog tells how long a new request would wait inside vLLM before it runs. vLLM takes the requests in the order in
// which they came, and one goes in when another one ends. With 8 that run, for 2 seconds each, that is 4 a second.
type backlog struct {
	past []progress
}

// progress is what vLLM had done at a time.
type progress struct {
	at    time.Time
	ended float64 // answers
	ranS  float64 // the time that all of these ran, without their wait
}

const speedOver = time.Minute // the answers of the last minute count, because their length changes

// look returns the wait of the next request, and how much longer each one after it waits. Both are 0 when none waits, and
// as long as no answer has ended.
func (b *backlog) look(page string) (wait, each time.Duration) {
	now := progress{
		at:    time.Now(),
		ended: total(page, "vllm:request_inference_time_seconds_count"),
		ranS:  total(page, "vllm:request_inference_time_seconds_sum"),
	}
	b.past = append(b.past, now)
	for len(b.past) > 1 && now.at.Sub(b.past[1].at) >= speedOver && now.ended > b.past[1].ended {
		b.past = b.past[1:]
	}
	waiting, ended := total(page, "vllm:num_requests_waiting"), now.ended-b.past[0].ended
	if waiting == 0 || ended == 0 {
		return 0, 0
	}
	perAnswer := (now.ranS - b.past[0].ranS) / ended / max(1, total(page, "vllm:num_requests_running"))
	return seconds(waiting * perAnswer), seconds(perAnswer)
}

// total adds up the series of one metric.
func total(page, metric string) (sum float64) {
	for line := range strings.Lines(page) {
		if strings.HasPrefix(line, metric+"{") {
			value, _ := strconv.ParseFloat(strings.TrimSpace(line[strings.LastIndex(line, " ")+1:]), 64)
			sum += value
		}
	}
	return sum
}

func (s *server) call(method, path string, body []byte, limit time.Duration) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), limit)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, method, s.url.String()+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	answer, err := s.client.Do(request)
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
