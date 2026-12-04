package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
)

// fake is a scripted MCP server. One instance answers on any transport.
type fake struct {
	// modern answers server/discover. Otherwise the fake wants initialize.
	modern bool
	// silent leaves server/discover unanswered, as some old servers do.
	silent bool
	// version is what initialize answers with.
	version string

	mu        sync.Mutex
	methods   []string
	responses []string
	headers   []http.Header
	changed   chan struct{}
	extraTool bool
}

func newFake(modern bool) *fake {
	return &fake{modern: modern, version: "2025-06-18", changed: make(chan struct{}, 1)}
}

func (f *fake) saw(method string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, m := range f.methods {
		if m == method {
			return true
		}
	}
	return false
}

func (f *fake) answered(id string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, r := range f.responses {
		if r == id {
			return true
		}
	}
	return false
}

func result(id json.RawMessage, v any) *message {
	b, _ := json.Marshal(v)
	return &message{JSONRPC: "2.0", ID: id, Result: b}
}

func rpcFail(id json.RawMessage, code int, text string, data any) *message {
	e := &RPCError{Code: code, Message: text}
	if data != nil {
		e.Data, _ = json.Marshal(data)
	}
	return &message{JSONRPC: "2.0", ID: id, Error: e}
}

var fakeCaps = map[string]any{
	"tools":     map[string]any{"listChanged": true},
	"prompts":   map[string]any{},
	"resources": map[string]any{},
}

// handle answers one message. push sends a message the client did not ask for.
func (f *fake) handle(m *message, push func(*message)) *message {
	f.mu.Lock()
	if m.Method != "" {
		f.methods = append(f.methods, m.Method)
	} else {
		f.responses = append(f.responses, string(m.ID))
	}
	extra := f.extraTool
	f.mu.Unlock()
	if !m.isRequest() {
		return nil
	}
	var p struct {
		Name      string                     `json:"name"`
		URI       string                     `json:"uri"`
		Cursor    string                     `json:"cursor"`
		Arguments map[string]json.RawMessage `json:"arguments"`
		Meta      map[string]json.RawMessage `json:"_meta"`
		Responses map[string]json.RawMessage `json:"inputResponses"`
		State     string                     `json:"requestState"`
	}
	_ = json.Unmarshal(m.Params, &p)
	if f.modern && m.Method != "initialize" {
		var v string
		_ = json.Unmarshal(p.Meta[metaPrefix+"protocolVersion"], &v)
		if v != "2026-07-28" {
			return rpcFail(m.ID, codeUnsupportedVersion, "Unsupported protocol version", map[string]any{"supported": []string{"2026-07-28"}})
		}
	}
	switch m.Method {
	case "server/discover":
		if f.silent {
			return nil
		}
		if !f.modern {
			return rpcFail(m.ID, codeMethodNotFound, "Method not found", nil)
		}
		return result(m.ID, map[string]any{
			"resultType": "complete", "supportedVersions": []string{"2026-07-28"}, "capabilities": fakeCaps,
			"_meta": map[string]any{metaPrefix + "serverInfo": map[string]any{"name": "fake", "version": "1.2"}},
		})
	case "initialize":
		if f.modern {
			return rpcFail(m.ID, codeMethodNotFound, "Method not found", nil)
		}
		return result(m.ID, map[string]any{
			"protocolVersion": f.version, "capabilities": fakeCaps,
			"serverInfo": map[string]any{"name": "fake", "version": "1.2"},
		})
	case "ping":
		return result(m.ID, map[string]any{})
	case "tools/list":
		if p.Cursor == "" {
			return result(m.ID, map[string]any{"nextCursor": "p2", "tools": []any{
				map[string]any{"name": "echo", "title": "Echo", "description": "says it back",
					"inputSchema": map[string]any{"type": "object", "properties": map[string]any{
						"text":   map[string]any{"type": "string", "x-mcp-header": "Text"},
						"count":  map[string]any{"type": "integer", "x-mcp-header": "Count"},
						"strict": map[string]any{"type": "boolean", "x-mcp-header": "Strict"},
					}},
					"annotations": map[string]any{"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false}},
				map[string]any{"name": "bad.name", "inputSchema": map[string]any{"type": "object"}},
			}})
		}
		tools := []any{
			map[string]any{"name": "act", "description": "does a thing", "inputSchema": map[string]any{"type": "object"}},
			map[string]any{"name": "act"},
			map[string]any{"name": "hidden"},
			map[string]any{"name": "badheader", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{
				"n": map[string]any{"type": "number", "x-mcp-header": "N"}}}},
		}
		if extra {
			tools = append(tools, map[string]any{"name": "late"})
		}
		return result(m.ID, map[string]any{"tools": tools})
	case "tools/call":
		return f.call(m, p.Name, p.Arguments, p.Responses, p.State, push)
	case "prompts/list":
		return result(m.ID, map[string]any{"prompts": []any{map[string]any{
			"name": "review", "title": "Review", "description": "reviews code",
			"arguments": []any{map[string]any{"name": "file", "required": true}},
		}}})
	case "prompts/get":
		var file string
		_ = json.Unmarshal(p.Arguments["file"], &file)
		return result(m.ID, map[string]any{"description": "a review", "messages": []any{
			map[string]any{"role": "user", "content": map[string]any{"type": "text", "text": "review " + file}},
			map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "image", "data": "aGk=", "mimeType": "image/png"}}},
		}})
	case "resources/list":
		if p.Cursor == "" {
			return result(m.ID, map[string]any{"nextCursor": "r2", "resources": []any{
				map[string]any{"uri": "file:///a", "name": "a", "mimeType": "text/plain"}}})
		}
		return result(m.ID, map[string]any{"resources": []any{map[string]any{"uri": "file:///b", "name": "b", "title": "B"}}})
	case "resources/read":
		if p.URI == "file:///missing" {
			return rpcFail(m.ID, -32002, "Resource not found", nil)
		}
		return result(m.ID, map[string]any{"contents": []any{
			map[string]any{"uri": p.URI, "mimeType": "text/plain", "text": "body of " + p.URI},
			map[string]any{"uri": p.URI + "#blob", "blob": "aGk="},
		}})
	case "subscriptions/listen":
		push(&message{JSONRPC: "2.0", Method: "notifications/subscriptions/acknowledged", Params: json.RawMessage(`{}`)})
		return nil
	}
	return rpcFail(m.ID, codeMethodNotFound, "Method not found", nil)
}

func (f *fake) call(m *message, name string, args, responses map[string]json.RawMessage, state string, push func(*message)) *message {
	text := func(s string) *message {
		return result(m.ID, map[string]any{"content": []any{map[string]any{"type": "text", "text": s}}})
	}
	switch name {
	case "echo":
		var s string
		_ = json.Unmarshal(args["text"], &s)
		return text("echo: " + s)
	case "fail":
		return result(m.ID, map[string]any{"isError": true, "content": []any{map[string]any{"type": "text", "text": "it broke"}}})
	case "structured":
		return result(m.ID, map[string]any{"structuredContent": map[string]any{"n": 1}})
	case "media":
		return result(m.ID, map[string]any{"content": []any{
			map[string]any{"type": "image", "data": "aGk=", "mimeType": "image/png"},
			map[string]any{"type": "resource_link", "uri": "file:///x", "name": "x"},
		}})
	case "embedded":
		return result(m.ID, map[string]any{"content": []any{
			map[string]any{"type": "resource", "resource": map[string]any{"uri": "file:///e", "text": "inner"}},
		}})
	case "boom":
		return rpcFail(m.ID, -32602, "Unknown tool", nil)
	case "garbage":
		return &message{JSONRPC: "2.0", ID: m.ID, Result: json.RawMessage(`"not an object"`)}
	case "slow":
		return nil
	case "die":
		os.Exit(1)
	case "notify":
		push(&message{JSONRPC: "2.0", Method: "notifications/tools/list_changed"})
		return text("notified")
	case "ask":
		if !f.modern {
			push(&message{JSONRPC: "2.0", ID: json.RawMessage(`"srv-1"`), Method: "roots/list"})
			push(&message{JSONRPC: "2.0", ID: json.RawMessage(`"srv-2"`), Method: "elicitation/create", Params: json.RawMessage(`{"message":"who"}`)})
			push(&message{JSONRPC: "2.0", ID: json.RawMessage(`"srv-3"`), Method: "sampling/createMessage", Params: json.RawMessage(`{}`)})
			push(&message{JSONRPC: "2.0", ID: json.RawMessage(`"srv-4"`), Method: "ping"})
			push(&message{JSONRPC: "2.0", ID: json.RawMessage(`"srv-5"`), Method: "nope/nope"})
			return text("asked")
		}
		if len(responses) == 0 {
			return result(m.ID, map[string]any{"resultType": "input_required", "requestState": "s1", "inputRequests": map[string]any{
				"who":   map[string]any{"method": "elicitation/create", "params": map[string]any{"message": "who"}},
				"roots": map[string]any{"method": "roots/list"},
				"model": map[string]any{"method": "sampling/createMessage", "params": map[string]any{}},
			}})
		}
		return text(fmt.Sprintf("state=%s who=%s roots=%s model=%s", state, responses["who"], responses["roots"], responses["model"]))
	case "loop":
		return result(m.ID, map[string]any{"resultType": "input_required", "inputRequests": map[string]any{
			"roots": map[string]any{"method": "roots/list"}}})
	case "unasked":
		return result(m.ID, map[string]any{"resultType": "input_required", "inputRequests": map[string]any{
			"x": map[string]any{"method": "nope/nope"}}})
	}
	return rpcFail(m.ID, -32602, "Unknown tool", nil)
}

// serveStdio runs the fake on the process's standard streams.
func (f *fake) serveStdio() {
	out := bufio.NewWriter(os.Stdout)
	var wmu sync.Mutex
	write := func(m *message) {
		b, _ := json.Marshal(m)
		wmu.Lock()
		out.Write(append(b, '\n'))
		out.Flush()
		wmu.Unlock()
	}
	fmt.Fprintln(os.Stderr, "fake server up")
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 0, scanInitial), scanMax)
	for sc.Scan() {
		var m message
		if json.Unmarshal(sc.Bytes(), &m) != nil {
			continue
		}
		if r := f.handle(&m, write); r != nil {
			write(r)
		}
	}
}

func TestMain(m *testing.M) {
	switch mode := os.Getenv("MCP_FAKE_STDIO"); mode {
	case "":
		os.Exit(m.Run())
	case "exit":
		os.Exit(3)
	case "hang":
		// Ignores end of input, so the client must signal it.
		time.Sleep(time.Hour)
	default:
		f := newFake(strings.HasPrefix(mode, "modern"))
		f.silent = mode == "silent"
		if mode == "ancient" {
			f.version = "1999-01-01"
		}
		f.serveStdio()
		os.Exit(0)
	}
}

func stdioServer(mode string) ServerConfig {
	return ServerConfig{Label: "fs", Command: []string{os.Args[0]}, Env: []string{"MCP_FAKE_STDIO=" + mode}}
}

func writeEvent(w http.ResponseWriter, event string, m *message) {
	b, _ := json.Marshal(m)
	if event != "" {
		fmt.Fprintf(w, "event: %s\n", event)
	}
	fmt.Fprintf(w, ": keep-alive\ndata: %s\n\n", b)
	w.(http.Flusher).Flush()
}

func (f *fake) modernHTTP(t *testing.T) *httptest.Server {
	f.modern = true
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		var m message
		_ = json.NewDecoder(r.Body).Decode(&m)
		f.mu.Lock()
		f.headers = append(f.headers, r.Header.Clone())
		f.mu.Unlock()
		if r.Header.Get("Mcp-Method") != m.Method || r.Header.Get("MCP-Protocol-Version") == "" {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(rpcFail(m.ID, codeHeaderMismatch, "Header mismatch", nil))
			return
		}
		if m.Method == "subscriptions/listen" {
			w.Header().Set("Content-Type", "text/event-stream")
			f.handle(&m, func(n *message) { writeEvent(w, "", n) })
			select {
			case <-f.changed:
				writeEvent(w, "", &message{JSONRPC: "2.0", Method: "notifications/tools/list_changed"})
				<-r.Context().Done()
			case <-r.Context().Done():
			}
			return
		}
		var pushed []*message
		resp := f.handle(&m, func(n *message) { pushed = append(pushed, n) })
		if resp == nil {
			<-r.Context().Done()
			return
		}
		if resp.Error != nil && resp.Error.modern() {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(resp)
			return
		}
		if len(pushed) > 0 || strings.Contains(string(m.Params), `"stream"`) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, n := range pushed {
				writeEvent(w, "", n)
			}
			writeEvent(w, "message", resp)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// legacyHTTP serves the fake over Streamable HTTP with a session and a GET stream.
func (f *fake) legacyHTTP(t *testing.T) *httptest.Server {
	stream := make(chan *message, 16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			w.Header().Set("Content-Type", "text/event-stream")
			w.(http.Flusher).Flush()
			for {
				select {
				case m := <-stream:
					writeEvent(w, "", m)
				case <-r.Context().Done():
					return
				}
			}
		case http.MethodDelete:
			f.mu.Lock()
			f.methods = append(f.methods, "DELETE")
			f.mu.Unlock()
			return
		}
		var m message
		_ = json.NewDecoder(r.Body).Decode(&m)
		if m.Method == "server/discover" {
			http.Error(w, "Bad Request: no valid session", http.StatusBadRequest)
			return
		}
		if m.Method != "initialize" && r.Header.Get(sessionHeader) != "sess-1" {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		f.mu.Lock()
		f.headers = append(f.headers, r.Header.Clone())
		f.mu.Unlock()
		resp := f.handle(&m, func(n *message) { stream <- n })
		if resp == nil {
			if m.isRequest() {
				<-r.Context().Done()
				return
			}
			w.WriteHeader(http.StatusAccepted)
			return
		}
		if m.Method == "initialize" {
			w.Header().Set(sessionHeader, "sess-1")
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// sseHTTP serves the fake over the deprecated HTTP+SSE transport. drop ends the stream.
func (f *fake) sseHTTP(t *testing.T) (srv *httptest.Server, drop func()) {
	stream := make(chan *message, 16)
	dropped := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("/sse", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: endpoint\ndata: /messages?s=1\n\n")
		w.(http.Flusher).Flush()
		for {
			select {
			case m := <-stream:
				writeEvent(w, "message", m)
			case <-dropped:
				return
			case <-r.Context().Done():
				return
			}
		}
	})
	mux.HandleFunc("/messages", func(w http.ResponseWriter, r *http.Request) {
		var m message
		_ = json.NewDecoder(r.Body).Decode(&m)
		w.WriteHeader(http.StatusAccepted)
		if resp := f.handle(&m, func(n *message) { stream <- n }); resp != nil {
			stream <- resp
		}
	})
	srv = httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, sync.OnceFunc(func() { close(dropped) })
}
