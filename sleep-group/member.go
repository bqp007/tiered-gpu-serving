// member runs the vLLM servers of a sleep group.
//
//	member serve    start or wake one vLLM; llama-swap's cmd
//	member sleep    put it to sleep; llama-swap's cmdStop
//	member metrics  one /metrics page for all of them; Prometheus scrapes it, asleep or not
//
// A vLLM process outlives `serve`. One that does not wake or sleep within -limit is killed, so that no
// GPU memory stays held; the next request starts it again. So does a request after its command changed.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const startLimit = 10 * time.Minute

var (
	port     = flag.Int("port", 0, "serve: the port that llama-swap calls")
	vllmPort = flag.Int("vllm-port", 0, "the port of vLLM")
	revision = flag.String("revision", "", "the settings of the group that this command comes from")
	pidFile  = flag.String("pid-file", "", "holds the ID and the command of the vLLM process")
	limit    = flag.Duration("limit", 30*time.Second, "longest wait for vLLM to sleep or to wake")
	logFile  = flag.String("log", "", "serve: where vLLM writes its output")
	servePID = flag.Int("serve-pid", 0, "sleep: the `serve` process to end")
	listen   = flag.String("listen", ":9100", "metrics: address of the page")
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		log.Fatal("usage: member serve|sleep|metrics [flags] [arguments]")
	}
	flag.CommandLine.Parse(os.Args[2:])
	switch os.Args[1] {
	case "serve":
		log.Fatal(serve(flag.Args()))
	case "sleep":
		if err := joinRevision(); err != nil {
			log.Fatal(err)
		}
		waitForRequests()
		setSleeping(true)
		if err := syscall.Kill(*servePID, syscall.SIGTERM); err != nil {
			log.Fatal(err)
		}
	case "metrics":
		http.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) { writeMetrics(w, flag.Args()) })
		log.Fatal(http.ListenAndServe(*listen, nil))
	default:
		log.Fatalf("unknown command %q", os.Args[1])
	}
}

// serve opens -port only once vLLM is awake, and returns when vLLM ends.
func serve(command []string) error {
	err := joinRevision()
	if err != nil {
		return err
	}
	err = waitForOtherRevisions()
	if err != nil {
		return err
	}
	if alive() && runs(command) {
		err = setSleeping(false)
	} else {
		kill()
		err = start(command)
	}
	if err != nil {
		return err
	}
	listener, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", *port))
	if err != nil {
		return err
	}
	go forward(listener)
	for alive() {
		time.Sleep(time.Second)
	}
	kill()
	return fmt.Errorf("vLLM ended")
}

func revisionFile() string {
	return filepath.Join(filepath.Dir(*pidFile), *revision+".lock")
}

// joinRevision says until this process ends that a member of this revision is awake or goes to sleep.
func joinRevision() error {
	_, err := lock(revisionFile(), syscall.LOCK_SH)
	return err
}

// waitForOtherRevisions returns when all members of other revisions sleep. When the settings of the group change,
// llama-swap starts servers while the ones it had still answer their last requests and hold the GPU memory.
func waitForOtherRevisions() error {
	files, err := filepath.Glob(filepath.Join(filepath.Dir(*pidFile), "*.lock"))
	for _, file := range files {
		if file != revisionFile() && err == nil {
			var other int
			if other, err = lock(file, syscall.LOCK_EX); err == nil {
				err = syscall.Close(other)
			}
		}
	}
	return err
}

func lock(path string, how int) (file int, err error) {
	file, err = syscall.Open(path, syscall.O_CREAT|syscall.O_RDWR|syscall.O_CLOEXEC, 0o644)
	if err != nil {
		return 0, err
	}
	for err = syscall.EINTR; err == syscall.EINTR; {
		err = syscall.Flock(file, how)
	}
	return file, err
}

// started gives the ID and the command of the last vLLM process; 0 when there was none.
func started() (pid int, command string) {
	text, _ := os.ReadFile(*pidFile)
	id, command, _ := strings.Cut(string(text), "\n")
	pid, _ = strconv.Atoi(id)
	return pid, command
}

func alive() bool {
	pid, _ := started()
	return pid != 0 && syscall.Kill(pid, 0) != syscall.ESRCH
}

func runs(command []string) bool {
	_, running := started()
	return running == strings.Join(command, " ")
}

// start gives vLLM its own session, so that it outlives this process and is killed with its workers.
// It also gives vLLM its own log: llama-swap waits for everything that holds this process's output open.
func start(command []string) error {
	output, err := os.OpenFile(*logFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	process := exec.Command(command[0], command[1:]...)
	process.Stdout, process.Stderr = output, output
	process.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := process.Start(); err != nil {
		return err
	}
	go process.Wait() // a dead child counts as alive until its parent has read its end
	state := fmt.Sprintf("%d\n%s", process.Process.Pid, strings.Join(command, " "))
	if err := os.WriteFile(*pidFile, []byte(state), 0o644); err != nil {
		return err
	}
	for deadline := time.Now().Add(startLimit); time.Now().Before(deadline); time.Sleep(200 * time.Millisecond) {
		if !alive() {
			kill()
			return fmt.Errorf("vLLM ended while it started")
		}
		if _, err := call(*vllmPort, "GET", "/health", 5*time.Second); err == nil {
			return nil
		}
	}
	kill()
	return fmt.Errorf("vLLM did not start within %s", startLimit)
}

// waitForRequests gives the requests in progress up to -limit to end. There are some only when llama-swap
// reloads its settings or stops.
func waitForRequests() {
	for deadline := time.Now().Add(*limit); time.Now().Before(deadline); time.Sleep(200 * time.Millisecond) {
		page, err := call(*vllmPort, "GET", "/metrics", 5*time.Second)
		if err != nil {
			return
		}
		busy := false
		for _, line := range strings.Split(string(page), "\n") {
			inProgress := strings.HasPrefix(line, "vllm:num_requests_running{") || strings.HasPrefix(line, "vllm:num_requests_waiting{")
			busy = busy || inProgress && !strings.HasSuffix(line, " 0.0")
		}
		if !busy {
			return
		}
	}
}

// setSleeping returns an error when it had to kill vLLM instead.
func setSleeping(sleeping bool) error {
	path := "/wake_up"
	if sleeping {
		path = "/sleep?level=1"
	}
	_, err := call(*vllmPort, "POST", path, *limit)
	if err == nil {
		var answer []byte
		var state struct {
			IsSleeping bool `json:"is_sleeping"`
		}
		if answer, err = call(*vllmPort, "GET", "/is_sleeping", 5*time.Second); err == nil {
			err = json.Unmarshal(answer, &state)
		}
		if err == nil && state.IsSleeping == sleeping {
			return nil
		}
	}
	kill()
	err = fmt.Errorf("%s failed, vLLM is killed: %w", path, err)
	log.Print(err)
	return err
}

// kill ends vLLM and its engine processes. Those can outlive vLLM itself and hold the GPU memory.
func kill() {
	pid, _ := started()
	for pid != 0 && syscall.Kill(-pid, syscall.SIGKILL) != syscall.ESRCH {
		time.Sleep(50 * time.Millisecond)
	}
}

func call(port int, method, path string, timeout time.Duration) ([]byte, error) {
	request, err := http.NewRequest(method, fmt.Sprintf("http://127.0.0.1:%d%s", port, path), nil)
	if err != nil {
		return nil, err
	}
	answer, err := (&http.Client{Timeout: timeout}).Do(request)
	if err != nil {
		return nil, err
	}
	defer answer.Body.Close()
	if answer.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("vLLM answered %s", answer.Status)
	}
	return io.ReadAll(answer.Body)
}

// forward passes connections on unread. When one side leaves, the other side is closed too: vLLM
// stops generating for a client that is gone.
func forward(listener net.Listener) {
	for {
		client, err := listener.Accept()
		if err != nil {
			log.Fatal(err)
		}
		go func() {
			defer client.Close()
			server, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", *vllmPort))
			if err != nil {
				return
			}
			defer server.Close()
			done := make(chan struct{}, 2)
			go func() { io.Copy(server, client); done <- struct{}{} }()
			go func() { io.Copy(client, server); done <- struct{}{} }()
			<-done
		}()
	}
}

// writeMetrics joins the pages of the vLLM servers on `ports`. Their series differ in model_name. It leaves
// comments out, because Prometheus wants each one once, and process metrics, because they have no model_name.
func writeMetrics(w http.ResponseWriter, ports []string) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	for _, text := range ports {
		port, _ := strconv.Atoi(text)
		page, err := call(port, "GET", "/metrics", 5*time.Second)
		if err != nil {
			continue // it starts, or it was killed
		}
		for _, line := range strings.Split(string(page), "\n") {
			if strings.HasPrefix(line, "vllm:") {
				fmt.Fprintln(w, line)
			}
		}
	}
}
