// load serve PORT: a fast stand-in for vLLM. load load URL CLIENTS SECONDS short|stream: the clients.
package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const chunks, gap = 100, 20 * time.Millisecond // one stream: 100 tokens at 50 tokens per second

func main() {
	if os.Args[1] == "serve" {
		http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("{}")) })
		http.HandleFunc("/is_sleeping", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(`{"is_sleeping":false}`)) })
		http.HandleFunc("/wake_up", func(w http.ResponseWriter, r *http.Request) {})
		http.HandleFunc("/v1/short", func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			w.Write([]byte(strings.Repeat("x", 4096)))
		})
		http.HandleFunc("/v1/stream", func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			for i := 0; i < chunks; i++ {
				time.Sleep(gap)
				fmt.Fprintf(w, "data: %d\n\n", time.Now().UnixNano())
				w.(http.Flusher).Flush()
			}
		})
		panic(http.ListenAndServe("127.0.0.1:"+os.Args[2], nil))
	}
	url, kind := os.Args[2], os.Args[5]
	n, _ := strconv.Atoi(os.Args[3])
	secs, _ := strconv.Atoi(os.Args[4])
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: n}}
	var mu sync.Mutex
	var took []time.Duration
	began := time.Now()
	errs, end := 0, began.Add(time.Duration(secs)*time.Second)
	body := strings.Repeat("y", 2048)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var mine []time.Duration
			bad := 0
			for time.Now().Before(end) {
				t := time.Now()
				resp, err := client.Post(url+"/v1/"+kind, "application/json", strings.NewReader(body))
				if err != nil {
					if bad == 0 && i == 0 {
						fmt.Print("[", err, "] ")
					}
					bad++
					continue
				}
				if kind == "short" {
					io.Copy(io.Discard, resp.Body)
					mine = append(mine, time.Since(t))
				} else {
					buf := make([]byte, 4096)
					for {
						k, err := resp.Body.Read(buf)
						now := time.Now().UnixNano()
						for _, f := range strings.Split(string(buf[:k]), "\n") {
							if v, e := strconv.ParseInt(strings.TrimPrefix(f, "data: "), 10, 64); e == nil {
								mine = append(mine, time.Duration(now-v))
							}
						}
						if err != nil {
							break
						}
					}
				}
				resp.Body.Close()
			}
			mu.Lock()
			took = append(took, mine...)
			errs += bad
			mu.Unlock()
		}()
	}
	wg.Wait()
	seconds := time.Since(began).Seconds() // the last streams end after `end`
	if len(took) == 0 {
		fmt.Println("nothing answered, errors", errs)
		return
	}
	sort.Slice(took, func(a, b int) bool { return took[a] < took[b] })
	at := func(q float64) float64 { return float64(took[int(q*float64(len(took)-1))].Microseconds()) / 1000 }
	fmt.Printf("count %d  %.0f/s  p50 %.2f ms  p99 %.2f ms  errors %d\n", len(took), float64(len(took))/seconds, at(.5), at(.99), errs)
}
