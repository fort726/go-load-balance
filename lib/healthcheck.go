package lib

import (
	"context"
	"log"
	"net/http"
	"sync"
	"time"
)

// HealthChecker performs periodic health checks on backends
type HealthChecker struct {
	pool     *Pool
	interval time.Duration
	path     string
	client   *http.Client
}

// NewHealthChecker creates a new health checker
func NewHealthChecker(pool *Pool, interval time.Duration) *HealthChecker {
	// Probe timeout: generous enough that a busy backend's slow /v1/models
	// response is not mistaken for an outage, but always finishing before the
	// next sweep is due, so short check intervals keep their cadence.
	// cmd/lb enforces interval >= 5s; the 4.5s floor covers direct lib users.
	timeout := min(10*time.Second, max(4500*time.Millisecond, interval-500*time.Millisecond))
	return &HealthChecker{
		pool:     pool,
		interval: interval,
		path:     "/v1/models",
		client: &http.Client{
			Timeout:   timeout,
			Transport: backendTransport,
		},
	}
}

// SetPath overrides the probe path (default /v1/models). Point it at a
// backend endpoint that answers locally — e.g. another lb's /health — when
// probes must not be proxied onward or show up in access logs.
func (hc *HealthChecker) SetPath(path string) {
	if path != "" {
		hc.path = path
	}
}

// Start begins periodic health checking in a background goroutine
func (hc *HealthChecker) Start(ctx context.Context) {
	ticker := time.NewTicker(hc.interval)
	defer ticker.Stop()

	// Run initial health check immediately
	hc.checkAll()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			hc.checkAll()
		}
	}
}

// checkAll checks health of all backends concurrently, so a handful of
// timing-out backends cannot make the sweep overrun the check interval.
func (hc *HealthChecker) checkAll() {
	backends := hc.pool.GetBackends()
	var wg sync.WaitGroup
	for _, backend := range backends {
		wg.Go(func() { hc.checkBackend(backend) })
	}
	wg.Wait()
}

// checkBackend checks health of a single backend
func (hc *HealthChecker) checkBackend(backend *Backend) {
	healthURL := backend.URL.String() + hc.path

	resp, err := hc.client.Get(healthURL)
	if err != nil {
		// Connection error
		if backend.MarkUnhealthy() {
			log.Printf("[HEALTH] %s marked as unhealthy (error: %v)", backend.URL.String(), err)
		}
		return
	}
	defer resp.Body.Close()

	// 2xx passes; so does 429 — a saturated backend (e.g. a node-level lb
	// whose ranks are all at --max-conns) is alive, and ejecting it would
	// shift load onto the rest and cascade. Anything else is unhealthy.
	if (resp.StatusCode >= 200 && resp.StatusCode < 300) || resp.StatusCode == http.StatusTooManyRequests {
		if backend.RecordCheckSuccess() {
			log.Printf("[HEALTH] %s marked as healthy", backend.URL.String())
		}
	} else {
		if backend.MarkUnhealthy() {
			log.Printf("[HEALTH] %s marked as unhealthy (status: %d)", backend.URL.String(), resp.StatusCode)
		}
	}
}
