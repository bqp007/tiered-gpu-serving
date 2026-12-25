// tgs-gpu runs the vLLM servers of one GPU, its members. One member has the GPU to itself. Several take turns: those in
// use are awake, the others sleep in system RAM.
//
// Its promise: a request reaches an awake member within the wait limit, or gets an error that says what to do.
// HTTP 503 comes at once: ask another copy. HTTP 429 comes after the whole wait limit: the GPU is full.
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
	"syscall"
	"time"
)

// drainLimit is for the requests of a member that left the settings, or of all when the program stops.
const drainLimit = 30 * time.Second

// Settings is the file tgs-gpu.json, which `tgs files` writes.
type Settings struct {
	RoomMB  int            `json:"room_mb"` // GPU memory for awake members
	Members []MemberConfig `json:"members"`
}

type MemberConfig struct {
	Name    string   `json:"name"`
	Command []string `json:"command"` // starts vLLM; the port is added
	WarmUp  WarmUp   `json:"warm_up"`
	StartS  float64  `json:"start_s"` // a server that does not answer by then is started again
	Alone   bool     `json:"alone"`   // it has the GPU to itself: it never sleeps, and all requests are for it

	// Only in a sleep group. The requests for a member that never sleeps have nothing to wait for.
	Key      string  `json:"key"`       // says which member a request is for; the router adds it
	MemoryMB int     `json:"memory_mb"` // held while awake
	WaitS    float64 `json:"wait_s"`    // longest wait of a request for an awake server
}

type WarmUp struct {
	Path string          `json:"path"`
	Body json.RawMessage `json:"body"`
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

func main() {
	file := flag.String("settings", "/etc/tgs-gpu/tgs-gpu.json", "the members; a changed file is applied")
	listen := flag.String("listen", ":8080", "requests, health and metrics")
	flag.Parse()

	group := &Group{}
	if err := follow(*file, group); err != nil {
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
	limit, cancel := context.WithTimeout(context.Background(), drainLimit)
	defer cancel()
	if err := server.Shutdown(limit); err != nil {
		log.Printf("requests in progress are cut: %v", err)
	}
	group.Stop()
}

// follow applies the settings now and after each change of the file.
func follow(file string, group *Group) error {
	text, settings, err := read(file)
	if err != nil {
		return err
	}
	group.Apply(settings)
	go func() {
		for applied := text; ; {
			time.Sleep(2 * time.Second)
			text, settings, err := read(file)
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

func read(file string) (string, Settings, error) {
	var settings Settings
	text, err := os.ReadFile(file)
	if err == nil {
		err = json.Unmarshal(text, &settings)
	}
	return string(text), settings, err
}

// handler passes on /v1/ only: vLLM's sleep calls stay inside.
func handler(group *Group) http.Handler {
	mux := http.NewServeMux()
	health := func(w http.ResponseWriter, r *http.Request) {
		if !group.Ready(r.PathValue("member")) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}
	mux.HandleFunc("GET /health", health)
	mux.HandleFunc("GET /health/{member}", health)
	mux.HandleFunc("GET /metrics", group.WriteMetrics)
	mux.HandleFunc("/v1/", func(w http.ResponseWriter, r *http.Request) {
		member := group.WithKey(r.Header.Get("X-Sleep-Group-Key"))
		if member == nil {
			http.Error(w, "unknown key", http.StatusUnauthorized)
			return
		}
		turn, err := group.Enter(r.Context(), member, r.Header.Get("X-Tgs-If-Free") != "")
		if err != nil {
			status := http.StatusServiceUnavailable
			if errors.Is(err, errNoRoom) {
				status = http.StatusTooManyRequests
			}
			w.Header().Set("Retry-After", "5")
			http.Error(w, err.Error(), status)
			return
		}
		defer group.Leave(turn)
		turn.server.serve(w, r, turn.frozen)
	})
	return mux
}
