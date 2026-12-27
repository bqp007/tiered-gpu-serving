package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

var waitLimits = [...]float64{0.1, 0.5, 1, 2, 5, 10, 30} // seconds

// counts is what the metrics page says about a member. Group.mu guards it.
type counts struct {
	waits    [len(waitLimits)]int // requests that waited at most waitLimits[i] for an awake server
	let      int                  // requests let in
	waitedS  float64
	refused  int // with 429: after the whole accepted wait, or at once by a full copy
	passedOn int // at once, for another copy to answer
	wakes    int
	pauses   int // of a busy member, for another one's turn
	frozen   int // servers killed because their requests made no progress
	ended    int // servers that ended while their member was in the settings, the frozen ones included
}

func (c *counts) waited(wait time.Duration, err error) {
	if err == nil {
		c.let++
		c.waitedS += wait.Seconds()
		for i, limit := range waitLimits {
			if wait.Seconds() <= limit {
				c.waits[i]++
			}
		}
	} else if errors.Is(err, errNoRoom) {
		c.refused++
	} else if !errors.Is(err, context.Canceled) { // that client left
		c.passedOn++
	}
}

func (c *counts) write(w io.Writer, member string) {
	label := fmt.Sprintf("model_name=%q", member)
	for i, limit := range waitLimits {
		fmt.Fprintf(w, "tgs_gpu_wait_seconds_bucket{%s,le=\"%g\"} %d\n", label, limit, c.waits[i])
	}
	fmt.Fprintf(w, "tgs_gpu_wait_seconds_bucket{%s,le=\"+Inf\"} %d\n", label, c.let)
	fmt.Fprintf(w, "tgs_gpu_wait_seconds_count{%s} %d\n", label, c.let)
	fmt.Fprintf(w, "tgs_gpu_wait_seconds_sum{%s} %g\n", label, c.waitedS)
	fmt.Fprintf(w, "tgs_gpu_refused_total{%s} %d\n", label, c.refused)
	fmt.Fprintf(w, "tgs_gpu_passed_on_total{%s} %d\n", label, c.passedOn)
	fmt.Fprintf(w, "tgs_gpu_wakes_total{%s} %d\n", label, c.wakes)
	fmt.Fprintf(w, "tgs_gpu_pauses_total{%s} %d\n", label, c.pauses)
	fmt.Fprintf(w, "tgs_gpu_servers_frozen_total{%s} %d\n", label, c.frozen)
	fmt.Fprintf(w, "tgs_gpu_servers_ended_total{%s} %d\n", label, c.ended)
}

// WriteMetrics answers with the metrics of this program and those of all its vLLM servers, asleep or not.
func (g *Group) WriteMetrics(w http.ResponseWriter, _ *http.Request) {
	var page bytes.Buffer // so that a slow reader does not hold mu
	var servers []*server
	g.mu.Lock()
	for _, m := range g.members {
		if m.retired { // its successor has the same name
			continue
		}
		fmt.Fprintf(&page, "tgs_gpu_state{model_name=%q,state=%q} 1\n", m.Name, m.state)
		m.counts.write(&page, m.Name)
		if m.server != nil {
			servers = append(servers, m.server)
		}
	}
	g.mu.Unlock()
	for _, s := range servers {
		page.WriteString(s.metrics(""))
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	w.Write(page.Bytes())
}
