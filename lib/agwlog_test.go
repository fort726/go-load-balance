package lib

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newAgwLoggedPool(t *testing.T, backendURL string, labels []string) (*Pool, string) {
	t.Helper()
	pool, err := NewPool([]string{backendURL})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "access.jsonl")
	reqLog, err := NewRequestLog(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := reqLog.SetFormat(LogFormatAgentGateway); err != nil {
		t.Fatal(err)
	}
	if err := reqLog.SetLabels(labels); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reqLog.Close() })
	pool.SetRequestLog(reqLog)
	return pool, path
}

// readAgwEntries polls the file until it holds want lines (the writer
// goroutine races the client seeing the response).
func readAgwEntries(t *testing.T, path string, want int) []map[string]any {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		data, err := os.ReadFile(path) // #nosec G304 -- test-owned temp path
		if err == nil {
			lines := strings.Split(strings.TrimSpace(string(data)), "\n")
			if len(data) > 0 && len(lines) >= want {
				entries := make([]map[string]any, len(lines))
				for i, line := range lines {
					if err := json.Unmarshal([]byte(line), &entries[i]); err != nil {
						t.Fatalf("line %d is not valid JSON: %v\n%s", i, err, line)
					}
				}
				return entries
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("log file did not reach %d entries in time", want)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestAgwLogNonStreaming(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"axk2","usage":{"prompt_tokens":11,"completion_tokens":322,"total_tokens":333},"choices":[{"message":{"content":"hi there"}}]}`))
	}))
	defer backend.Close()

	pool, path := newAgwLoggedPool(t, backend.URL, nil)
	lb := httptest.NewServer(pool)
	defer lb.Close()

	reqBody := `{"model":"axk2","temperature":0.95,"max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`
	req, _ := http.NewRequest("POST", lb.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-Id", "req-abc-123")
	req.Header.Set("Authorization", "Bearer secret-token")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]

	checks := map[string]any{
		"level":                         "info",
		"scope":                         "request",
		"http.method":                   "POST",
		"http.path":                     "/v1/chat/completions",
		"http.status":                   float64(200),
		"protocol":                      "llm",
		"gen_ai.request.temperature":    0.95,
		"request.headers.x-request-id":  "req-abc-123",
		"request.headers.authorization": "Bearer",
		"llm.streaming":                 false,
		"llm.requestModel":              "axk2",
		"llm.responseModel":             "axk2",
		"llm.inputTokens":               float64(11),
		"llm.outputTokens":              float64(322),
		"llm.totalTokens":               float64(333),
		"llm.prompt":                    `[{"role":"user","content":"hello"}]`,
		"llm.completion":                `["hi there"]`,
		"llm.params":                    `{"temperature":0.95,"max_tokens":100}`,
		"response.headers.content-type": "application/json",
	}
	for k, want := range checks {
		if got := e[k]; got != want {
			t.Errorf("%s = %#v, want %#v", k, got, want)
		}
	}
	if _, ok := e["endpoint"]; !ok {
		t.Errorf("endpoint missing")
	}
	if _, ok := e["src.addr"]; !ok {
		t.Errorf("src.addr missing")
	}
	if d, _ := e["duration"].(string); !strings.HasSuffix(d, "ms") {
		t.Errorf("duration = %#v, want <n>ms", e["duration"])
	}
}

func TestAgwLogStreamingSSE(t *testing.T) {
	sse := "data: {\"model\":\"axk2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"}}]}\n\n" +
		"data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7},\"choices\":[]}\n\n" +
		"data: [DONE]\n\n"
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sse))
	}))
	defer backend.Close()

	pool, path := newAgwLoggedPool(t, backend.URL, []string{"gateway=bench/axk2-router", "route=benchmark"})
	lb := httptest.NewServer(pool)
	defer lb.Close()

	reqBody := `{"model":"axk2","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	resp, err := http.Post(lb.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]
	checks := map[string]any{
		"gateway":           "bench/axk2-router",
		"route":             "benchmark",
		"llm.streaming":     true,
		"llm.responseModel": "axk2",
		"llm.inputTokens":   float64(5),
		"llm.outputTokens":  float64(2),
		"llm.totalTokens":   float64(7),
		"llm.completion":    `["Hello world"]`,
	}
	for k, want := range checks {
		if got := e[k]; got != want {
			t.Errorf("%s = %#v, want %#v", k, got, want)
		}
	}
}

func TestParseLogLabelsInvalid(t *testing.T) {
	if _, err := parseLogLabels([]string{"noequals"}); err == nil {
		t.Fatal("expected error for label without '='")
	}
}

func TestAgwLogToolCallsAndReasoningNonStreaming(t *testing.T) {
	respBody := `{"model":"axk2","choices":[{"message":{"content":null,"reasoning_content":"let me think","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Seoul\"}"}}]}}]}`
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(respBody))
	}))
	defer backend.Close()

	pool, path := newAgwLoggedPool(t, backend.URL, nil)
	lb := httptest.NewServer(pool)
	defer lb.Close()

	reqBody := `{"model":"axk2","messages":[{"role":"user","content":"weather?"}]}`
	resp, err := http.Post(lb.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]
	var completion []map[string]any
	if err := json.Unmarshal([]byte(e["llm.completion"].(string)), &completion); err != nil {
		t.Fatalf("llm.completion not an object array: %v\n%v", err, e["llm.completion"])
	}
	if got := completion[0]["reasoning_content"]; got != "let me think" {
		t.Errorf("reasoning_content = %#v", got)
	}
	tcs := completion[0]["tool_calls"].([]any)
	fn := tcs[0].(map[string]any)["function"].(map[string]any)
	if fn["name"] != "get_weather" || fn["arguments"] != `{"city":"Seoul"}` {
		t.Errorf("tool call = %#v", tcs[0])
	}
}

func TestAgwLogToolCallsStreamingSSE(t *testing.T) {
	sse := "data: {\"model\":\"axk2\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_9\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"ci\"}}]}}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ty\\\":\\\"Seoul\\\"}\"}}]}}]}\n\n" +
		"data: [DONE]\n\n"
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sse))
	}))
	defer backend.Close()

	pool, path := newAgwLoggedPool(t, backend.URL, nil)
	lb := httptest.NewServer(pool)
	defer lb.Close()

	reqBody := `{"model":"axk2","stream":true,"messages":[{"role":"user","content":"weather?"}]}`
	resp, err := http.Post(lb.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]
	var completion []map[string]any
	if err := json.Unmarshal([]byte(e["llm.completion"].(string)), &completion); err != nil {
		t.Fatalf("llm.completion not an object array: %v\n%v", err, e["llm.completion"])
	}
	if got := completion[0]["reasoning_content"]; got != "thinking" {
		t.Errorf("reasoning_content = %#v", got)
	}
	fn := completion[0]["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if fn["name"] != "get_weather" || fn["arguments"] != `{"city":"Seoul"}` {
		t.Errorf("tool call = %#v", fn)
	}
}

func TestAgwLogRawBody(t *testing.T) {
	respBody := `{"model":"axk2","choices":[{"message":{"content":"hi"}}]}`
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(respBody))
	}))
	defer backend.Close()

	pool, err := NewPool([]string{backend.URL})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "access.jsonl")
	reqLog, err := NewRequestLog(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := reqLog.SetFormat(LogFormatAgentGateway); err != nil {
		t.Fatal(err)
	}
	reqLog.SetIncludeRawBody(true)
	t.Cleanup(func() { _ = reqLog.Close() })
	pool.SetRequestLog(reqLog)
	lb := httptest.NewServer(pool)
	defer lb.Close()

	reqBody := `{"model":"axk2","messages":[{"role":"user","content":"hello"}]}`
	resp, err := http.Post(lb.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]
	if got := e["request.body"]; got != reqBody {
		t.Errorf("request.body = %#v", got)
	}
	if got := e["response.body"]; got != respBody {
		t.Errorf("response.body = %#v", got)
	}
}

func TestAgwLogPlainContentStaysString(t *testing.T) {
	// 일반 채팅 응답의 llm.completion 은 기존/서비스 로그와 동일하게 문자열 배열 유지
	respBody := `{"model":"axk2","choices":[{"message":{"content":"plain text"}}]}`
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(respBody))
	}))
	defer backend.Close()

	pool, path := newAgwLoggedPool(t, backend.URL, nil)
	lb := httptest.NewServer(pool)
	defer lb.Close()

	resp, err := http.Post(lb.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"axk2","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()

	e := readAgwEntries(t, path, 1)[0]
	if got := e["llm.completion"]; got != `["plain text"]` {
		t.Errorf("llm.completion = %#v, want [\"plain text\"]", got)
	}
}
