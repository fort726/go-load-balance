package lib

// agentgateway-compatible log format (--log-format agentgateway): one flat
// JSON object per request, matching the shape of the service-side
// agentgateway access log so both tiers can share one collection pipeline.
// Request headers are logged (with credentials redacted), which is how an
// upstream-assigned request ID (e.g. x-request-id) survives into this log
// for end-to-end tracing. llm.* fields are derived by parsing the captured
// request/response bodies; parsing happens on the writer goroutine, never on
// the request path.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/url"
	"sort"
	"strings"
)

// redactedHeaders are request headers whose value is credential-bearing.
// Only the scheme word is kept (e.g. "Bearer"), mirroring the service-side
// gateway log.
var redactedHeaders = map[string]bool{
	"authorization":       true,
	"proxy-authorization": true,
	"x-api-key":           true,
	"api-key":             true,
	"cookie":              true,
}

// parseLogLabels parses --log-label key=value pairs.
func parseLogLabels(raw []string) ([][2]string, error) {
	labels := make([][2]string, 0, len(raw))
	for _, s := range raw {
		k, v, ok := strings.Cut(s, "=")
		if !ok || k == "" {
			return nil, fmt.Errorf("invalid --log-label %q (want key=value)", s)
		}
		labels = append(labels, [2]string{k, v})
	}
	return labels, nil
}

// obuf builds a JSON object with insertion-ordered keys, so log lines keep
// the stable field order of the reference format.
type obuf struct {
	b bytes.Buffer
	n int
}

func (o *obuf) add(key string, v any) {
	vb, err := jsonMarshalNoEscape(v)
	if err != nil {
		return // skip unencodable field rather than lose the line
	}
	if o.n == 0 {
		o.b.WriteByte('{')
	} else {
		o.b.WriteByte(',')
	}
	o.n++
	kb, _ := jsonMarshalNoEscape(key)
	o.b.Write(kb)
	o.b.WriteByte(':')
	o.b.Write(vb)
}

func (o *obuf) bytes() []byte {
	if o.n == 0 {
		return []byte("{}\n")
	}
	o.b.WriteString("}\n")
	return o.b.Bytes()
}

// jsonMarshalNoEscape is json.Marshal without HTML escaping and without the
// encoder's trailing newline.
func jsonMarshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// agwLine renders one record in the agentgateway-compatible format.
// rawBody additionally embeds the untouched request/response bodies as
// request.body / response.body string fields for offline analysis.
func agwLine(rec *logRecord, labels [][2]string, rawBody bool) []byte {
	req := parseLLMRequest(rec.reqBody)
	resp := parseLLMResponse(rec.respBody, rec.respHeaders.Get("Content-Type"))

	scheme := "http"
	if rec.tls {
		scheme = "https"
	}
	pathOnly := rec.path
	if u, err := url.ParseRequestURI(rec.path); err == nil {
		pathOnly = u.Path
	}

	o := &obuf{}
	o.add("level", "info")
	o.add("time", rec.end.UTC().Format("2006-01-02T15:04:05.999999Z07:00"))
	o.add("scope", "request")
	for _, kv := range labels {
		o.add(kv[0], kv[1])
	}
	if rec.backend != "" {
		o.add("endpoint", hostPortOf(rec.backend))
	}
	o.add("src.addr", rec.remoteAddr)
	o.add("http.method", rec.method)
	o.add("http.host", rec.host)
	o.add("http.path", pathOnly)
	o.add("http.version", rec.proto)
	o.add("http.status", rec.status)
	if req.isLLM {
		o.add("protocol", "llm")
	}
	if req.temperature != nil {
		o.add("gen_ai.request.temperature", *req.temperature)
	}
	o.add("duration", fmt.Sprintf("%dms", rec.end.Sub(rec.start).Milliseconds()))
	o.add("request.method", rec.method)
	o.add("request.uri", scheme+"://"+rec.host+rec.path)
	o.add("request.host", rec.host)
	o.add("request.scheme", scheme)
	o.add("request.path", pathOnly)
	o.add("request.pathAndQuery", rec.path)
	o.add("request.version", rec.proto)
	addHeaders(o, "request.headers.", rec.reqHeaders, true)
	o.add("request.startTime", rec.start.UTC().Format("2006-01-02T15:04:05.999999Z07:00"))
	o.add("request.endTime", rec.end.UTC().Format("2006-01-02T15:04:05.999999Z07:00"))
	o.add("response.code", rec.status)
	addHeaders(o, "response.headers.", rec.respHeaders, false)
	if req.isLLM {
		o.add("llm.streaming", resp.streaming)
		if req.model != "" {
			o.add("llm.requestModel", req.model)
		}
		if resp.model != "" {
			o.add("llm.responseModel", resp.model)
		}
		o.add("llm.provider", "custom")
		if resp.usage != nil {
			o.add("llm.inputTokens", resp.usage.PromptTokens)
			o.add("llm.outputTokens", resp.usage.CompletionTokens)
			o.add("llm.totalTokens", resp.usage.TotalTokens)
		}
		if req.promptJSON != "" {
			o.add("llm.prompt", req.promptJSON)
		}
		if resp.completionJSON != "" {
			o.add("llm.completion", resp.completionJSON)
		}
		if req.paramsJSON != "" {
			o.add("llm.params", req.paramsJSON)
		}
	}
	if rawBody {
		if len(rec.reqBody) > 0 {
			o.add("request.body", string(rec.reqBody))
		}
		if len(rec.respBody) > 0 {
			o.add("response.body", string(rec.respBody))
		}
	}
	if rec.reqTrunc {
		o.add("request_truncated", true)
	}
	if rec.respTrunc {
		o.add("response_truncated", true)
	}
	return o.bytes()
}

// addHeaders emits headers under prefix with lowercased names in sorted
// order (map iteration is random; sorted keeps lines diffable). Multi-valued
// headers are comma-joined. Credential headers keep only the scheme word.
func addHeaders(o *obuf, prefix string, h map[string][]string, redact bool) {
	if len(h) == 0 {
		return
	}
	keys := make([]string, 0, len(h))
	for k := range h {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		lk := strings.ToLower(k)
		v := strings.Join(h[k], ",")
		if redact && redactedHeaders[lk] {
			v, _, _ = strings.Cut(v, " ")
		}
		o.add(prefix+lk, v)
	}
}

// hostPortOf strips the scheme from a backend URL, e.g.
// "http://192.168.72.62:8000" -> "192.168.72.62:8000".
func hostPortOf(backend string) string {
	if u, err := url.Parse(backend); err == nil && u.Host != "" {
		return u.Host
	}
	return backend
}

// llmReqMeta is what agwLine needs from a captured request body.
type llmReqMeta struct {
	isLLM       bool
	model       string
	temperature *float64
	promptJSON  string
	paramsJSON  string
}

// parseLLMRequest extracts model, prompt and sampling params from an
// OpenAI-style request body. A body that is not such a request (or not JSON
// at all) yields isLLM=false and the llm.* fields are omitted.
func parseLLMRequest(body []byte) llmReqMeta {
	var m llmReqMeta
	if len(body) == 0 {
		return m
	}
	var req struct {
		Model            string          `json:"model"`
		Messages         json.RawMessage `json:"messages"`
		Prompt           json.RawMessage `json:"prompt"`
		Temperature      *float64        `json:"temperature"`
		TopP             *float64        `json:"top_p"`
		TopK             *int            `json:"top_k"`
		MaxTokens        *int            `json:"max_tokens"`
		MaxCompletionTok *int            `json:"max_completion_tokens"`
		PresencePenalty  *float64        `json:"presence_penalty"`
		FrequencyPenalty *float64        `json:"frequency_penalty"`
		Seed             *int64          `json:"seed"`
		N                *int            `json:"n"`
		Stop             json.RawMessage `json:"stop"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return m
	}
	hasMessages := len(req.Messages) > 0 && !bytes.Equal(req.Messages, []byte("null"))
	hasPrompt := len(req.Prompt) > 0 && !bytes.Equal(req.Prompt, []byte("null"))
	if !hasMessages && !hasPrompt {
		return m
	}
	m.isLLM = true
	m.model = req.Model
	m.temperature = req.Temperature
	if hasMessages {
		m.promptJSON = compactString(req.Messages)
	} else {
		m.promptJSON = compactString(req.Prompt)
	}

	p := &obuf{}
	if req.Temperature != nil {
		p.add("temperature", *req.Temperature)
	}
	if req.TopP != nil {
		p.add("top_p", *req.TopP)
	}
	if req.TopK != nil {
		p.add("top_k", *req.TopK)
	}
	if req.MaxTokens != nil {
		p.add("max_tokens", *req.MaxTokens)
	}
	if req.MaxCompletionTok != nil {
		p.add("max_completion_tokens", *req.MaxCompletionTok)
	}
	if req.PresencePenalty != nil {
		p.add("presence_penalty", *req.PresencePenalty)
	}
	if req.FrequencyPenalty != nil {
		p.add("frequency_penalty", *req.FrequencyPenalty)
	}
	if req.Seed != nil {
		p.add("seed", *req.Seed)
	}
	if req.N != nil {
		p.add("n", *req.N)
	}
	if len(req.Stop) > 0 && !bytes.Equal(req.Stop, []byte("null")) {
		p.add("stop", json.RawMessage(req.Stop))
	}
	if p.n > 0 {
		m.paramsJSON = strings.TrimSuffix(string(p.bytes()), "\n")
	}
	return m
}

// compactString compacts raw JSON into a string value ("[{...}]" form used
// by llm.prompt), falling back to the raw text when compaction fails.
func compactString(raw json.RawMessage) string {
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		return string(raw)
	}
	return buf.String()
}

type llmUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// llmRespMeta is what agwLine needs from a captured response body.
type llmRespMeta struct {
	streaming      bool
	model          string
	usage          *llmUsage
	completionJSON string
}

// parseLLMResponse extracts model, usage and the completion text(s) from an
// OpenAI-style response. SSE streams are reassembled from their data chunks;
// usage is taken from the final chunk that carries it (present when the
// client requested stream_options.include_usage).
func parseLLMResponse(body []byte, contentType string) llmRespMeta {
	var m llmRespMeta
	if strings.Contains(contentType, "text/event-stream") {
		m.streaming = true
		parseSSE(body, &m)
		return m
	}
	if len(body) == 0 {
		return m
	}
	var resp struct {
		Model   string    `json:"model"`
		Usage   *llmUsage `json:"usage"`
		Choices []struct {
			Message struct {
				Content          json.RawMessage `json:"content"`
				ReasoningContent json.RawMessage `json:"reasoning_content"`
				Reasoning        json.RawMessage `json:"reasoning"`
				ToolCalls        json.RawMessage `json:"tool_calls"`
			} `json:"message"`
			Text json.RawMessage `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &resp); err != nil {
		return m
	}
	m.model = resp.Model
	m.usage = resp.Usage
	items := make([]any, 0, len(resp.Choices))
	for _, c := range resp.Choices {
		msg := completionMsg{
			Content:   rawOrNil(c.Message.Content),
			Reasoning: firstRaw(c.Message.ReasoningContent, c.Message.Reasoning),
			ToolCalls: rawOrNil(c.Message.ToolCalls),
		}
		if msg.Content == nil && msg.Reasoning == nil && msg.ToolCalls == nil {
			if s, ok := rawToString(c.Text); ok {
				items = append(items, s)
			}
			continue
		}
		items = append(items, msg.simplify())
	}
	m.completionJSON = marshalCompletion(items)
	return m
}

// sseChoiceAcc reassembles one choice from its stream of deltas.
type sseChoiceAcc struct {
	content   strings.Builder
	reasoning strings.Builder
	toolCalls map[int]*sseToolCallAcc
	maxTC     int
}

// sseToolCallAcc reassembles one tool call: id/type/name arrive once,
// function.arguments arrives in fragments.
type sseToolCallAcc struct {
	id, typ, name string
	args          strings.Builder
}

// parseSSE walks "data:" events, accumulating per-choice delta content,
// reasoning and tool calls, and keeping the last model/usage seen.
func parseSSE(body []byte, m *llmRespMeta) {
	parts := map[int]*sseChoiceAcc{}
	maxIdx := -1
	for _, line := range bytes.Split(body, []byte("\n")) {
		line = bytes.TrimRight(line, "\r")
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		data = bytes.TrimSpace(data)
		if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
			continue
		}
		var chunk struct {
			Model   string    `json:"model"`
			Usage   *llmUsage `json:"usage"`
			Choices []struct {
				Index int `json:"index"`
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
					ToolCalls        []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Type     string `json:"type"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
				Text string `json:"text"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(data, &chunk); err != nil {
			continue
		}
		if chunk.Model != "" {
			m.model = chunk.Model
		}
		if chunk.Usage != nil {
			m.usage = chunk.Usage
		}
		for _, c := range chunk.Choices {
			acc := parts[c.Index]
			if acc == nil {
				acc = &sseChoiceAcc{toolCalls: map[int]*sseToolCallAcc{}, maxTC: -1}
				parts[c.Index] = acc
			}
			acc.content.WriteString(c.Delta.Content)
			acc.content.WriteString(c.Text)
			acc.reasoning.WriteString(c.Delta.ReasoningContent)
			acc.reasoning.WriteString(c.Delta.Reasoning)
			for _, tc := range c.Delta.ToolCalls {
				t := acc.toolCalls[tc.Index]
				if t == nil {
					t = &sseToolCallAcc{}
					acc.toolCalls[tc.Index] = t
				}
				if tc.ID != "" {
					t.id = tc.ID
				}
				if tc.Type != "" {
					t.typ = tc.Type
				}
				if tc.Function.Name != "" {
					t.name = tc.Function.Name
				}
				t.args.WriteString(tc.Function.Arguments)
				if tc.Index > acc.maxTC {
					acc.maxTC = tc.Index
				}
			}
			if c.Index > maxIdx {
				maxIdx = c.Index
			}
		}
	}
	if maxIdx < 0 {
		return
	}
	items := make([]any, 0, maxIdx+1)
	for i := 0; i <= maxIdx; i++ {
		acc := parts[i]
		if acc == nil {
			items = append(items, "")
			continue
		}
		msg := completionMsg{}
		if acc.content.Len() > 0 {
			msg.Content = acc.content.String()
		}
		if acc.reasoning.Len() > 0 {
			msg.Reasoning = acc.reasoning.String()
		}
		if acc.maxTC >= 0 {
			calls := make([]any, 0, acc.maxTC+1)
			for j := 0; j <= acc.maxTC; j++ {
				t := acc.toolCalls[j]
				if t == nil {
					continue
				}
				calls = append(calls, map[string]any{
					"id":   t.id,
					"type": t.typ,
					"function": map[string]any{
						"name":      t.name,
						"arguments": t.args.String(),
					},
				})
			}
			msg.ToolCalls = calls
		}
		if msg.Content == nil && msg.Reasoning == nil && msg.ToolCalls == nil {
			items = append(items, "")
			continue
		}
		items = append(items, msg.simplify())
	}
	m.completionJSON = marshalCompletion(items)
}

// rawToString unwraps a JSON string value; non-string content (e.g. content
// parts array) is kept as compact JSON text.
func rawToString(raw json.RawMessage) (string, bool) {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return "", false
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, true
	}
	return compactString(raw), true
}

// completionMsg is one reassembled choice. Content and Reasoning hold a
// string (or raw JSON for non-string content); ToolCalls holds the tool call
// list.
type completionMsg struct {
	Content   any `json:"content,omitempty"`
	Reasoning any `json:"reasoning_content,omitempty"`
	ToolCalls any `json:"tool_calls,omitempty"`
}

// simplify keeps llm.completion elements service-log compatible: a choice
// that is plain text stays a bare string; anything carrying reasoning or
// tool calls becomes an object.
func (m completionMsg) simplify() any {
	if m.Reasoning == nil && m.ToolCalls == nil {
		if s, ok := m.Content.(string); ok {
			return s
		}
	}
	return m
}

// rawOrNil returns raw JSON as a decoded-friendly value, or nil when absent.
func rawOrNil(raw json.RawMessage) any {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	return json.RawMessage(raw)
}

// firstRaw returns the first present raw value.
func firstRaw(raws ...json.RawMessage) any {
	for _, r := range raws {
		if v := rawOrNil(r); v != nil {
			return v
		}
	}
	return nil
}

// marshalCompletion renders the reassembled choices as the JSON array string
// used by llm.completion.
func marshalCompletion(items []any) string {
	if len(items) == 0 {
		return ""
	}
	b, err := jsonMarshalNoEscape(items)
	if err != nil {
		return ""
	}
	return string(b)
}
