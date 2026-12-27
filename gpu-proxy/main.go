// tgs-gpu runs the vLLM servers of one GPU, its members. One member has the GPU to itself. Several take turns: those in
// use are awake, the others sleep in system RAM.
//
// Its promise: a request reaches an awake member within the accepted wait, or gets an error that says what to do.
// HTTP 503 comes at once: ask another copy. HTTP 429 says that the wait would be, or was, longer than the team accepts.
// In a sleep group, the accepted wait of a stream also counts inside vLLM, until its first part: see refuseLate.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

// Settings is the file tgs-gpu.json, which `tgs files` writes.
type Settings struct {
	RoomMB  int            `json:"room_mb"` // GPU memory for awake members
	Members []MemberConfig `json:"members"`

	// From keys.json. By member, the SHA-256 of the keys that its clients may send. A key says which member a request is
	// for.
	Keys map[string][]string `json:"-"`
}

type MemberConfig struct {
	Name          string   `json:"name"`
	Command       []string `json:"command"` // starts vLLM; the port is added
	WarmUp        WarmUp   `json:"warm_up"`
	StartS        float64  `json:"start_s"`         // a server that does not answer by then is started again
	WaitS         float64  `json:"wait_s"`          // longest wait of a request, for the GPU and inside its server
	RestartLimitS float64  `json:"restart_limit_s"` // for the answers in progress, when the server has to stop
	Alone         bool     `json:"alone"`           // it has the GPU to itself, and never sleeps
	MemoryMB      int      `json:"memory_mb"`       // held while awake; only in a sleep group
	Main          bool     `json:"main"`            // the router asks this copy first; only in a sleep group
}

type WarmUp struct {
	Path string          `json:"path"`
	Body json.RawMessage `json:"body"`
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

func main() {
	members := flag.String("settings", "/etc/tgs-gpu/tgs-gpu.json", "the members; a changed file is applied")
	keys := flag.String("keys", "/etc/tgs-keys/keys.json", "the keys of the clients, as SHA-256; the same")
	listen := flag.String("listen", ":8080", "requests, health and metrics")
	flag.Parse()

	group := &Group{}
	if err := follow(*members, *keys, group); err != nil {
		log.Fatal(err)
	}
	server := &http.Server{Addr: *listen, Handler: handler(group)}
	stopped, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()
	go func() {
		if err := server.ListenAndServe(); err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()
	<-stopped.Done()
	go server.Shutdown(context.Background()) // takes no new connection
	group.Stop()
	lastParts, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	server.Shutdown(lastParts) // on their way to the clients
}

// follow applies the settings now and after each change of a file.
func follow(membersFile, keysFile string, group *Group) error {
	text, settings, err := read(membersFile, keysFile)
	if err != nil {
		return err
	}
	group.Apply(settings)
	go func() {
		for applied := text; ; {
			time.Sleep(2 * time.Second)
			text, settings, err := read(membersFile, keysFile)
			if err != nil {
				log.Printf("the settings stay as they are: %v", err)
			} else if text != applied {
				log.Print("the settings changed")
				applied = text
				group.Apply(settings)
			}
		}
	}()
	return nil
}

func read(membersFile, keysFile string) (string, Settings, error) {
	var settings Settings
	members, err := os.ReadFile(membersFile)
	if err != nil {
		return "", settings, err
	}
	keys, err := os.ReadFile(keysFile)
	if err != nil {
		return "", settings, err
	}
	err = errors.Join(json.Unmarshal(members, &settings), json.Unmarshal(keys, &settings.Keys))
	return string(members) + string(keys), settings, err
}

// handler passes on /v1/ only: vLLM's sleep calls stay inside.
func handler(group *Group) http.Handler {
	mux := http.NewServeMux()
	ifFree := func(r *http.Request) bool { return r.Header.Get("X-Tgs-If-Free") != "" }
	health := func(w http.ResponseWriter, r *http.Request) {
		if !group.Ready(r.PathValue("member"), ifFree(r)) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}
	mux.HandleFunc("GET /health", health)
	mux.HandleFunc("GET /health/{member}", health)
	mux.HandleFunc("GET /metrics", group.WriteMetrics)
	mux.HandleFunc("/v1/", func(w http.ResponseWriter, r *http.Request) {
		member := group.WithKey(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer "))
		if member == nil {
			http.Error(w, "this key opens no model here: send Authorization: Bearer <key>", http.StatusUnauthorized)
			return
		}
		turn, err := group.Enter(r.Context(), member, ifFree(r))
		if err != nil {
			status := http.StatusServiceUnavailable
			if errors.Is(err, errNoRoom) {
				status = http.StatusTooManyRequests
			}
			w.Header().Set("Retry-After", retryAfter)
			http.Error(w, err.Error(), status)
			return
		}
		refused := false
		defer func() { group.Leave(turn, refused) }()
		refused = turn.server.serve(w, r, turn.frozen, turn.late)
	})
	return mux
}
