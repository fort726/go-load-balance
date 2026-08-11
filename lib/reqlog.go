package lib

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// Request/response logging (--log-to): every request handled by the pool is
// appended to a log file as one JSON object per line. Two formats are
// supported (--log-format): "pair" (default), pairing the request body with
// the response body, and "agentgateway", a flat agentgateway-compatible
// object carrying HTTP metadata, request headers (so an upstream-assigned
// request ID survives into this log) and derived llm.* fields.
//
// Bodies are tee'd as they stream, so long-lived SSE responses are captured
// without buffering the proxy path. Formatting and file writes happen on a
// dedicated writer goroutine behind a bounded queue: a slow or stalled log
// disk can never block request handling. When the queue is full the entry is
// dropped (and counted) instead of waited on.

// reqLogMaxCapture bounds how many bytes of a request or response body are
// retained in memory (and logged) per request — a DoS guard only, matching
// affinityMaxBody; real LLM traffic never approaches it. The stream itself
// keeps flowing past the cap; only the logged copy is cut off, flagged with
// request_truncated/response_truncated.
const reqLogMaxCapture = 1 << 30 // 1 GiB

// reqLogQueueDepth bounds the writer queue. Records hold body snapshots, so
// the worst-case memory held by the queue is depth × captured body sizes;
// with LLM traffic the queue is effectively empty unless the log disk stalls.
const reqLogQueueDepth = 1024

// Log formats accepted by SetFormat.
const (
	LogFormatPair         = "pair"
	LogFormatAgentGateway = "agentgateway"
)

// RequestLog appends request/response records to a JSONL file.
type RequestLog struct {
	f       *os.File
	format  string
	labels  [][2]string
	rawBody bool

	ch      chan *logRecord
	wg      sync.WaitGroup
	closing atomic.Bool
	dropped atomic.Uint64
	// failed suppresses repeated write-error logging until a write succeeds.
	// Touched only by the writer goroutine.
	failed bool
}

// NewRequestLog opens path for appending, creating it if needed, and starts
// the writer goroutine.
func NewRequestLog(path string) (*RequestLog, error) {
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o640) // #nosec G302 G304 -- path is the operator's --log-to flag; group-readable so log shippers can collect it
	if err != nil {
		return nil, err
	}
	l := &RequestLog{
		f:      f,
		format: LogFormatPair,
		ch:     make(chan *logRecord, reqLogQueueDepth),
	}
	l.wg.Add(1)
	go l.run()
	return l, nil
}

// SetFormat selects the log line format. Call before serving traffic.
func (l *RequestLog) SetFormat(format string) error {
	switch format {
	case LogFormatPair, LogFormatAgentGateway:
		l.format = format
		return nil
	default:
		return fmt.Errorf("unknown log format %q (want %q or %q)", format, LogFormatPair, LogFormatAgentGateway)
	}
}

// SetLabels sets static key=value pairs injected verbatim into every
// agentgateway-format entry (e.g. gateway=..., listener=..., route=...).
// Call before serving traffic.
func (l *RequestLog) SetLabels(raw []string) error {
	labels, err := parseLogLabels(raw)
	if err != nil {
		return err
	}
	l.labels = labels
	return nil
}

// SetIncludeRawBody controls whether agentgateway-format entries embed the
// full raw request/response bodies (request.body / response.body). Roughly
// doubles line size for large prompts. Call before serving traffic.
func (l *RequestLog) SetIncludeRawBody(v bool) {
	l.rawBody = v
}

// Close stops the writer after draining queued records and closes the file.
func (l *RequestLog) Close() error {
	if l.closing.CompareAndSwap(false, true) {
		close(l.ch)
	}
	l.wg.Wait()
	return l.f.Close()
}

// run is the writer goroutine: formats records and appends them to the file.
func (l *RequestLog) run() {
	defer l.wg.Done()
	for rec := range l.ch {
		var line []byte
		switch l.format {
		case LogFormatAgentGateway:
			line = agwLine(rec, l.labels, l.rawBody)
		default:
			line = pairLine(rec)
		}
		if line == nil {
			continue
		}
		if _, err := l.f.Write(line); err != nil {
			if !l.failed {
				log.Printf("[REQLOG] failed to write entry: %v", err)
			}
			l.failed = true
			continue
		}
		l.failed = false
	}
}

// enqueue hands a finished record to the writer without ever blocking the
// request goroutine. Records are dropped (and counted) when the queue is
// full or the log is closing.
func (l *RequestLog) enqueue(rec *logRecord) {
	if l.closing.Load() {
		return
	}
	select {
	case l.ch <- rec:
	default:
		if n := l.dropped.Add(1); n == 1 || n%1000 == 0 {
			log.Printf("[REQLOG] writer queue full, dropped %d entries so far", n)
		}
	}
}

// logRecord is the point-in-time snapshot of one request/response pair,
// taken on the request goroutine at finish() and consumed by the writer.
type logRecord struct {
	start, end  time.Time
	method      string
	path        string // RequestURI (path and query)
	host        string
	proto       string
	remoteAddr  string
	tls         bool
	status      int
	backend     string
	reqHeaders  http.Header
	respHeaders http.Header
	reqBody     []byte
	respBody    []byte
	reqTrunc    bool
	respTrunc   bool
}

// reqLogEntry is the JSON shape of one "pair"-format line. Request and
// Response hold the raw body when it is valid JSON (the normal case for
// OpenAI-style requests), the body as a string otherwise (e.g. SSE streams),
// or null when empty.
type reqLogEntry struct {
	Time              time.Time `json:"time"`
	DurationMs        int64     `json:"duration_ms"`
	Method            string    `json:"method"`
	Path              string    `json:"path"`
	Status            int       `json:"status"`
	Backend           string    `json:"backend,omitempty"`
	Request           any       `json:"request"`
	RequestTruncated  bool      `json:"request_truncated,omitempty"`
	Response          any       `json:"response"`
	ResponseTruncated bool      `json:"response_truncated,omitempty"`
}

// pairLine renders a record in the original pair format.
func pairLine(rec *logRecord) []byte {
	e := &reqLogEntry{
		Time:              rec.start.UTC(),
		DurationMs:        rec.end.Sub(rec.start).Milliseconds(),
		Method:            rec.method,
		Path:              rec.path,
		Status:            rec.status,
		Backend:           rec.backend,
		Request:           bodyValue(rec.reqBody),
		RequestTruncated:  rec.reqTrunc,
		Response:          bodyValue(rec.respBody),
		ResponseTruncated: rec.respTrunc,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(e); err != nil {
		log.Printf("[REQLOG] failed to encode entry: %v", err)
		return nil
	}
	return buf.Bytes()
}

// capBuffer captures up to reqLogMaxCapture bytes. Write never fails and
// always reports the full length, so a TeeReader through it never disturbs
// the stream it observes. It is locked because the transport may still be
// draining the request body from its write loop when the capture is
// finalized.
type capBuffer struct {
	mu        sync.Mutex
	buf       bytes.Buffer
	truncated bool
	// limit overrides reqLogMaxCapture when > 0 (tests only)
	limit int
}

func (c *capBuffer) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	limit := c.limit
	if limit == 0 {
		limit = reqLogMaxCapture
	}
	if room := limit - c.buf.Len(); room < len(p) {
		c.truncated = true
		if room > 0 {
			c.buf.Write(p[:room])
		}
	} else {
		c.buf.Write(p)
	}
	return len(p), nil
}

func (c *capBuffer) snapshot() ([]byte, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return bytes.Clone(c.buf.Bytes()), c.truncated
}

// reqLogCapture accumulates one request/response pair. Methods are nil-safe
// so call sites don't branch on whether logging is enabled.
type reqLogCapture struct {
	log         *RequestLog
	start       time.Time
	method      string
	path        string
	host        string
	proto       string
	remoteAddr  string
	tls         bool
	reqHeaders  http.Header
	respHeaders http.Header
	backend     string
	status      int
	reqBuf      capBuffer
	respBuf     capBuffer
}

type teeReadCloser struct {
	io.Reader
	io.Closer
}

// begin wires capture into a request: the body is tee'd into the capture as
// the proxy consumes it, and the returned writer records status, response
// headers and response bytes. The caller must defer finish() on the returned
// capture.
func (l *RequestLog) begin(w http.ResponseWriter, r *http.Request) (*reqLogCapture, http.ResponseWriter) {
	c := &reqLogCapture{
		log:        l,
		start:      time.Now(),
		method:     r.Method,
		path:       r.URL.RequestURI(),
		host:       r.Host,
		proto:      r.Proto,
		remoteAddr: r.RemoteAddr,
		tls:        r.TLS != nil,
		reqHeaders: r.Header.Clone(),
	}
	if r.Body != nil && r.Body != http.NoBody {
		r.Body = teeReadCloser{io.TeeReader(r.Body, &c.reqBuf), r.Body}
	}
	return c, &logResponseWriter{ResponseWriter: w, c: c}
}

// setBackend records which backend serves the request.
func (c *reqLogCapture) setBackend(b *Backend) {
	if c == nil {
		return
	}
	c.backend = b.URL.String()
}

// finish snapshots the accumulated pair and enqueues it for the writer.
func (c *reqLogCapture) finish() {
	if c == nil {
		return
	}
	status := c.status
	if status == 0 {
		// Handler returned without writing anything; net/http sends 200.
		status = http.StatusOK
	}
	reqBody, reqTrunc := c.reqBuf.snapshot()
	respBody, respTrunc := c.respBuf.snapshot()
	c.log.enqueue(&logRecord{
		start:       c.start,
		end:         time.Now(),
		method:      c.method,
		path:        c.path,
		host:        c.host,
		proto:       c.proto,
		remoteAddr:  c.remoteAddr,
		tls:         c.tls,
		status:      status,
		backend:     c.backend,
		reqHeaders:  c.reqHeaders,
		respHeaders: c.respHeaders,
		reqBody:     reqBody,
		respBody:    respBody,
		reqTrunc:    reqTrunc,
		respTrunc:   respTrunc,
	})
}

// bodyValue embeds a captured body in the log entry: raw when valid JSON,
// as a string otherwise, nil when empty.
func bodyValue(b []byte) any {
	if len(b) == 0 {
		return nil
	}
	if json.Valid(b) {
		return json.RawMessage(b)
	}
	return string(b)
}

// logResponseWriter records the status code and response headers, and tees
// response bytes into the capture on their way to the client.
type logResponseWriter struct {
	http.ResponseWriter
	c *reqLogCapture
}

func (w *logResponseWriter) WriteHeader(code int) {
	if w.c.status == 0 {
		w.c.status = code
		w.c.respHeaders = w.ResponseWriter.Header().Clone()
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *logResponseWriter) Write(p []byte) (int, error) {
	if w.c.status == 0 {
		w.c.status = http.StatusOK
		w.c.respHeaders = w.ResponseWriter.Header().Clone()
	}
	w.c.respBuf.Write(p)
	return w.ResponseWriter.Write(p)
}

// Unwrap lets http.NewResponseController reach the underlying writer's Flush
// and deadline methods, which ReverseProxy needs to stream SSE responses.
func (w *logResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}
