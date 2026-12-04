package mcp

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	agentic "github.com/wow-look-at-my/agentic-loop"
)

// host records what the client tells its host.
type host struct {
	mu      sync.Mutex
	states  []ServerState
	changed []ListKind
	stderr  []string
}

func (h *host) config(servers ...ServerConfig) Config {
	return Config{
		Servers:      servers,
		ClientName:   "test",
		RestartDelay: 20 * time.Millisecond,
		ProbeTimeout: 200 * time.Millisecond,
		Roots: func(context.Context) ([]Root, error) {
			return []Root{{URI: "file:///work", Name: "work"}}, nil
		},
		Elicit: func(_ context.Context, req ElicitRequest) (ElicitResult, error) {
			content, _ := json.Marshal(map[string]string{"name": req.Server + "/" + req.Mode})
			return ElicitResult{Action: "accept", Content: content}, nil
		},
		Sample: func(context.Context, SamplingRequest) (json.RawMessage, error) {
			return json.RawMessage(`{"role":"assistant"}`), nil
		},
		OnServerState: func(st ServerState) {
			h.mu.Lock()
			h.states = append(h.states, st)
			h.mu.Unlock()
		},
		OnListChanged: func(_ string, what ListKind) {
			h.mu.Lock()
			h.changed = append(h.changed, what)
			h.mu.Unlock()
		},
		OnStderr: func(_, line string) {
			h.mu.Lock()
			h.stderr = append(h.stderr, line)
			h.mu.Unlock()
		},
	}
}

func (h *host) sawChange(what ListKind) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, k := range h.changed {
		if k == what {
			return true
		}
	}
	return false
}

func (h *host) sawPhase(p Phase) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, st := range h.states {
		if st.Phase == p {
			return true
		}
	}
	return false
}

// up connects a client and waits for the first outcome of every server.
func up(t *testing.T, cfg Config) *MCP {
	t.Helper()
	m, err := New(cfg)
	require.NoError(t, err)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		assert.NoError(t, m.Close(ctx))
	})
	m.Connect()
	m.Connect()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	require.True(t, m.Settled(ctx), "servers did not settle: %+v", m.States())
	return m
}

func ready(t *testing.T, m *MCP) ServerState {
	t.Helper()
	st := m.States()[0]
	require.Equal(t, PhaseReady, st.Phase, "state: %+v", st)
	return st
}

// run calls a tool of the first server by the server's own name for it.
func run(t *testing.T, m *MCP, name, args string) (agentic.ToolResult, error) {
	t.Helper()
	tl := &tool{srv: m.servers[0], wire: wireTool{Name: name}}
	return tl.Execute(context.Background(), json.RawMessage(args))
}

// transports is each way to reach the same fake server.
func transports(t *testing.T) map[string]func(t *testing.T) (ServerConfig, *fake) {
	return map[string]func(t *testing.T) (ServerConfig, *fake){
		"stdio modern": func(*testing.T) (ServerConfig, *fake) { return stdioServer("modern"), nil },
		"stdio legacy": func(*testing.T) (ServerConfig, *fake) { return stdioServer("legacy"), nil },
		"stdio silent": func(*testing.T) (ServerConfig, *fake) { return stdioServer("silent"), nil },
		"http modern": func(t *testing.T) (ServerConfig, *fake) {
			f := newFake(true)
			return ServerConfig{Label: "fs", URL: f.modernHTTP(t).URL, Headers: map[string]string{"X-Key": "k"}, UserAgent: "ua"}, f
		},
		"http legacy": func(t *testing.T) (ServerConfig, *fake) {
			f := newFake(false)
			return ServerConfig{Label: "fs", URL: f.legacyHTTP(t).URL, Headers: map[string]string{"X-Key": "k"}, UserAgent: "ua"}, f
		},
		"http+sse": func(t *testing.T) (ServerConfig, *fake) {
			f := newFake(false)
			srv, _ := f.sseHTTP(t)
			return ServerConfig{Label: "fs", URL: srv.URL + "/sse", Headers: map[string]string{"X-Key": "k"}, UserAgent: "ua"}, f
		},
	}
}

func TestEveryTransportOffersTheSameServer(t *testing.T) {
	for name, build := range transports(t) {
		t.Run(name, func(t *testing.T) {
			cfg, f := build(t)
			cfg.DenyTools = []string{"hidden"}
			cfg.ReadonlyTools = []string{"ech*"}
			h := &host{}
			m := up(t, h.config(cfg))
			st := ready(t, m)

			modern := strings.Contains(name, "modern")
			if modern {
				assert.Equal(t, "2026-07-28", st.Version)
			} else {
				assert.Equal(t, "2025-06-18", st.Version)
			}
			assert.Equal(t, "fake", st.ServerName)
			assert.Equal(t, "1.2", st.ServerVersion)
			assert.Equal(t, 1, st.Prompts)
			if name == "http+sse" {
				assert.Equal(t, "http+sse", st.Transport)
				require.Len(t, st.Warnings, 1)
				assert.Contains(t, st.Warnings[0], "deprecated")
			}

			tools := m.Tools()
			var names []string
			for _, d := range tools.Decls() {
				names = append(names, d.Name)
			}
			if name == "http modern" {
				assert.Equal(t, []string{"fs__echo", "fs__act"}, names)
			} else {
				assert.Equal(t, []string{"fs__echo", "fs__act", "fs__badheader"}, names)
			}
			echo, _ := tools.Find("fs__echo")
			d := echo.Decl()
			assert.True(t, d.Readonly, "the host declared it read-only")
			assert.True(t, d.Vouched())
			assert.Contains(t, string(d.InputSchema), "x-mcp-header", "the schema passes through verbatim")
			act, _ := tools.Find("fs__act")
			assert.False(t, act.Decl().Readonly)
			assert.True(t, act.Decl().Unvouched)
			assert.True(t, st.Tools[0].ClaimsReadonly)
			assert.Equal(t, "Echo", st.Tools[0].Title)

			var reasons []string
			for _, e := range st.Excluded {
				reasons = append(reasons, e.Name+": "+e.Reason)
			}
			joined := strings.Join(reasons, "\n")
			assert.Contains(t, joined, "bad.name: the advertised name")
			assert.Contains(t, joined, "act: the server lists this name more than once")
			if name == "http modern" {
				assert.Contains(t, joined, "badheader: bad x-mcp-header annotation")
			}

			res, err := echo.Execute(context.Background(), json.RawMessage(`{"text":"héllo","count":3,"strict":true}`))
			require.NoError(t, err)
			assert.Equal(t, "echo: héllo", res.Content)
			assert.False(t, res.IsError)
			if name == "http modern" {
				f.mu.Lock()
				var last http.Header
				for _, hd := range f.headers {
					if hd.Get("Mcp-Method") == "tools/call" {
						last = hd
					}
				}
				f.mu.Unlock()
				assert.Equal(t, "tools/call", last.Get("Mcp-Method"))
				assert.Equal(t, "echo", last.Get("Mcp-Name"))
				assert.Equal(t, "=?base64?aMOpbGxv?=", last.Get("Mcp-Param-Text"))
				assert.Equal(t, "3", last.Get("Mcp-Param-Count"))
				assert.Equal(t, "true", last.Get("Mcp-Param-Strict"))
				assert.Equal(t, "k", last.Get("X-Key"))
				assert.Equal(t, "ua", last.Get("User-Agent"))
			}
			if name == "http legacy" {
				f.mu.Lock()
				last := f.headers[len(f.headers)-1]
				f.mu.Unlock()
				assert.Equal(t, "2025-06-18", last.Get("MCP-Protocol-Version"))
			}

			res, err = run(t, m, "fail", "")
			require.NoError(t, err)
			assert.True(t, res.IsError)
			assert.Equal(t, "it broke", res.Content)

			res, err = run(t, m, "structured", `{}`)
			require.NoError(t, err)
			assert.JSONEq(t, `{"n":1}`, res.Content)
			assert.JSONEq(t, `{"n":1}`, string(res.Structured))

			res, err = run(t, m, "media", `{"stream":1}`)
			require.NoError(t, err)
			require.Len(t, res.Parts, 2)
			assert.Equal(t, agentic.ToolContentPart{Type: "image", Data: "aGk=", MimeType: "image/png"}, res.Parts[0])
			assert.Equal(t, "file:///x", res.Parts[1].URI)
			assert.Contains(t, res.Content, "image, resource_link file:///x")

			res, err = run(t, m, "embedded", `{}`)
			require.NoError(t, err)
			assert.Equal(t, "inner", res.Content)
			assert.Equal(t, "file:///e", res.Parts[0].URI)

			res, err = run(t, m, "boom", `{}`)
			require.NoError(t, err, "a refusal of the server is the model's to read")
			assert.True(t, res.IsError)
			assert.Equal(t, "mcp error -32602: Unknown tool", res.Content)

			_, err = run(t, m, "garbage", `{}`)
			assert.ErrorContains(t, err, "bad tools/call result")

			res, err = run(t, m, "ask", `{}`)
			require.NoError(t, err)
			if modern {
				assert.Contains(t, res.Content, `state=s1 who={"action":"accept","content":{"name":"fs/form"}}`)
				assert.Contains(t, res.Content, `roots={"roots":[{"uri":"file:///work","name":"work"}]}`)
				assert.Contains(t, res.Content, `model={"role":"assistant"}`)
				res, err = run(t, m, "loop", `{}`)
				require.NoError(t, err)
				assert.True(t, res.IsError)
				assert.Contains(t, res.Content, "asked for input 4 times")
				res, err = run(t, m, "unasked", `{}`)
				require.NoError(t, err)
				assert.Contains(t, res.Content, "did not declare support for nope/nope")
			} else {
				assert.Equal(t, "asked", res.Content)
				if f != nil {
					for _, id := range []string{`"srv-1"`, `"srv-2"`, `"srv-3"`, `"srv-4"`, `"srv-5"`} {
						assert.Eventually(t, func() bool { return f.answered(id) }, 5*time.Second, 5*time.Millisecond, id)
					}
				}
			}

			res, err = run(t, m, "notify", `{}`)
			require.NoError(t, err)
			assert.Equal(t, "notified", res.Content)
			if name != "http legacy" {
				assert.Eventually(t, func() bool { return h.sawChange(ListTools) }, 5*time.Second, 5*time.Millisecond)
			}

			prompts := m.Prompts()
			require.Len(t, prompts, 1)
			assert.Equal(t, Prompt{Server: "fs", Name: "review", Title: "Review", Description: "reviews code",
				Arguments: []PromptArgument{{Name: "file", Required: true}}}, prompts[0])
			pr, err := m.GetPrompt(context.Background(), "fs", "review", map[string]string{"file": "a.go"})
			require.NoError(t, err)
			require.Len(t, pr.Messages, 2)
			assert.Equal(t, "review a.go", pr.Messages[0].Text)
			assert.Equal(t, "image", pr.Messages[1].Parts[0].Type)
			_, err = m.GetPrompt(context.Background(), "nope", "review", nil)
			assert.ErrorContains(t, err, `no mcp server has the label "nope"`)

			src := m.Sources()[0]
			assert.Equal(t, "fs", src.ID())
			assert.Equal(t, "fs", src.Name())
			list, truncated, err := src.List(context.Background(), 10)
			require.NoError(t, err)
			assert.False(t, truncated)
			require.Len(t, list, 2)
			assert.Equal(t, "B", list[1].Label())
			list, truncated, err = src.List(context.Background(), 1)
			require.NoError(t, err)
			assert.True(t, truncated)
			assert.Len(t, list, 1)
			body, err := src.Read(context.Background(), "file:///a")
			require.NoError(t, err)
			require.Len(t, body, 2)
			assert.Equal(t, "body of file:///a", body[0].Text)
			assert.Equal(t, "file:///a#blob", body[1].URI)
			_, err = src.Read(context.Background(), "file:///missing")
			assert.ErrorContains(t, err, "Resource not found")

			if strings.HasPrefix(name, "stdio") {
				h.mu.Lock()
				assert.Contains(t, h.stderr, "fake server up")
				h.mu.Unlock()
			}
		})
	}
}

func TestACallThatGetsNoAnswerTimesOutAndNamesTheServer(t *testing.T) {
	for _, name := range []string{"stdio modern", "http modern", "http+sse"} {
		t.Run(name, func(t *testing.T) {
			cfg, _ := transports(t)[name](t)
			cfg.CallTimeout = 100 * time.Millisecond
			m := up(t, (&host{}).config(cfg))
			ready(t, m)
			_, err := run(t, m, "slow", `{}`)
			assert.ErrorContains(t, err, `mcp server "fs" did not answer tools/call "slow" within`)

			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			tl := &tool{srv: m.servers[0], wire: wireTool{Name: "slow"}}
			_, err = tl.Execute(ctx, nil)
			assert.ErrorIs(t, err, context.Canceled)
		})
	}
}

func TestAServerThatDiesMidCallSaysTheCallMayHaveRun(t *testing.T) {
	h := &host{}
	m := up(t, h.config(stdioServer("modern")))
	ready(t, m)
	_, err := run(t, m, "die", `{}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `mcp server "fs": server exited (exit status 1) during tools/call "die". The call may or may not have taken effect.`)

	// The client connects again on its fixed delay, and the tools come back.
	assert.Eventually(t, func() bool { return h.sawPhase(PhaseFailed) }, 5*time.Second, 5*time.Millisecond)
	assert.Eventually(t, func() bool { _, ok := m.Tools().Find("fs__echo"); return ok }, 10*time.Second, 10*time.Millisecond)
}

func TestAnHTTPSSEStreamThatDropsFailsTheCallsInFlight(t *testing.T) {
	f := newFake(false)
	srv, drop := f.sseHTTP(t)
	m := up(t, (&host{}).config(ServerConfig{Label: "fs", URL: srv.URL + "/sse"}))
	ready(t, m)
	errs := make(chan error, 1)
	go func() {
		_, err := run(t, m, "slow", `{}`)
		errs <- err
	}()
	require.Eventually(t, func() bool { return f.saw("tools/call") }, 5*time.Second, 5*time.Millisecond)
	drop()
	err := <-errs
	require.Error(t, err)
	assert.Contains(t, err.Error(), "event stream dropped")
	assert.Contains(t, err.Error(), "may or may not have taken effect")
}

func TestAServerThatCannotStartIsRetriedAndReported(t *testing.T) {
	h := &host{}
	m := up(t, h.config(
		ServerConfig{Label: "missing", Command: []string{"/nonexistent/mcp-server"}},
		stdioServer("exit"),
	))
	st := m.States()
	assert.Equal(t, PhaseFailed, st[0].Phase)
	assert.ErrorContains(t, st[0].Err, "/nonexistent/mcp-server")
	assert.Empty(t, m.Tools())
	assert.Eventually(t, func() bool { return m.States()[0].Attempts >= 3 }, 5*time.Second, 5*time.Millisecond, "no cap on the retries")
	assert.Eventually(t, func() bool {
		st := m.States()[1]
		return st.Phase == PhaseFailed && st.Err != nil && strings.Contains(st.Err.Error(), "exit status 3")
	}, 5*time.Second, 5*time.Millisecond)

	_, err := (&tool{srv: m.servers[0], wire: wireTool{Name: "x"}}).Execute(context.Background(), nil)
	assert.ErrorContains(t, err, `mcp server "missing" is not connected`)
	_, _, err = m.Sources()[0].List(context.Background(), 1)
	assert.ErrorIs(t, err, errNotConnected)
	_, err = m.Sources()[0].Read(context.Background(), "x")
	assert.ErrorIs(t, err, errNotConnected)
	_, err = m.GetPrompt(context.Background(), "missing", "p", nil)
	assert.ErrorContains(t, err, "is not connected")

	require.NoError(t, m.Stop("missing"))
	assert.Equal(t, PhaseStopped, m.States()[0].Phase)
	require.NoError(t, m.Restart("missing"))
	assert.Eventually(t, func() bool { return m.States()[0].Phase != PhaseStopped }, 5*time.Second, 5*time.Millisecond)
	assert.Error(t, m.Stop("nope"))
	assert.Error(t, m.Restart("nope"))
}

func TestAnUnknownHandshakeVersionIsANamedFailure(t *testing.T) {
	m := up(t, (&host{}).config(stdioServer("ancient")))
	st := m.States()[0]
	assert.Equal(t, PhaseFailed, st.Phase)
	assert.ErrorContains(t, st.Err, `protocol version "1999-01-01"`)
}

func TestAServerThatIgnoresEndOfInputIsSignalled(t *testing.T) {
	c, err := startStdio(stdioServer("hang"), nil, nil)
	require.NoError(t, err)
	assert.Equal(t, errClosed, c.cause())
	start := time.Now()
	c.close()
	assert.Less(t, time.Since(start), 2*shutdownStep+time.Second)
	assert.ErrorContains(t, c.cause(), "server exited")
	assert.Error(t, c.notify(context.Background(), "x", nil))
	_, err = c.call(context.Background(), "x", nil, callInfo{})
	assert.Error(t, err)
}

func TestAModernServerChoosesAmongTheVersionsItLists(t *testing.T) {
	s := &session{client: &Config{}}
	modern, err := s.readDiscover(rpcFail(nil, codeUnsupportedVersion, "no", map[string]any{"supported": []string{"2026-07-28", "2025-11-25"}}))
	require.NoError(t, err)
	assert.True(t, modern)
	assert.Equal(t, "2026-07-28", s.rev.version)

	modern, err = s.readDiscover(rpcFail(nil, codeUnsupportedVersion, "no", map[string]any{"supported": []string{"2025-11-25"}}))
	require.NoError(t, err)
	assert.False(t, modern, "a server with only handshake versions gets initialize")

	_, err = s.readDiscover(rpcFail(nil, codeUnsupportedVersion, "no", map[string]any{"supported": []string{"2030-01-01"}}))
	assert.ErrorContains(t, err, "no protocol version in common: the server supports 2030-01-01")

	_, err = s.readDiscover(rpcFail(nil, codeHeaderMismatch, "bad header", nil))
	assert.ErrorContains(t, err, "server refused the probe")

	modern, err = s.readDiscover(result(nil, map[string]any{"unrelated": true}))
	require.NoError(t, err)
	assert.False(t, modern)

	assert.ErrorContains(t, s.readInitialize(context.Background(), nil, rpcFail(nil, -32000, "nope", nil)), "server refused initialize")
	assert.ErrorContains(t, s.readInitialize(context.Background(), nil, &message{Result: json.RawMessage(`[]`)}), "bad initialize result")
}

func TestAnEndpointThatSpeaksNoMCPIsAFailureThatNamesBothTries(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	t.Cleanup(srv.Close)
	m := up(t, (&host{}).config(ServerConfig{Label: "web", URL: srv.URL}))
	st := m.States()[0]
	assert.Equal(t, PhaseFailed, st.Phase)
	assert.ErrorContains(t, st.Err, "answered neither Streamable HTTP")

	denied := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "no token", http.StatusUnauthorized)
	}))
	t.Cleanup(denied.Close)
	m = up(t, (&host{}).config(ServerConfig{Label: "web", URL: denied.URL}))
	assert.ErrorContains(t, m.States()[0].Err, "http status 401: no token")
}

func TestALostSessionEndsTheConnection(t *testing.T) {
	f := newFake(false)
	srv := f.legacyHTTP(t)
	m := up(t, (&host{}).config(ServerConfig{Label: "fs", URL: srv.URL}))
	ready(t, m)
	c := m.servers[0].session().conn().(*httpConn)
	other := "gone"
	c.session.Store(&other)
	_, err := run(t, m, "echo", `{}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "may or may not have taken effect")
	select {
	case <-c.done():
		assert.ErrorContains(t, c.cause(), "server ended the session")
	case <-time.After(5 * time.Second):
		t.Fatal("the connection did not end")
	}
	assert.Eventually(t, func() bool { return f.saw("DELETE") }, 5*time.Second, 5*time.Millisecond)
}

func TestAModernHTTPServerPushesAListChange(t *testing.T) {
	f := newFake(true)
	srv := f.modernHTTP(t)
	h := &host{}
	m := up(t, h.config(ServerConfig{Label: "fs", URL: srv.URL}))
	ready(t, m)
	require.Eventually(t, func() bool { return f.saw("subscriptions/listen") }, 5*time.Second, 5*time.Millisecond)
	f.mu.Lock()
	f.extraTool = true
	f.mu.Unlock()
	f.changed <- struct{}{}
	assert.Eventually(t, func() bool { return h.sawChange(ListTools) }, 5*time.Second, 5*time.Millisecond)
	_, ok := m.Tools().Find("fs__late")
	assert.True(t, ok, "the changed list is read again")

	m.servers[0].notified("notifications/prompts/list_changed")
	assert.Eventually(t, func() bool { return h.sawChange(ListPrompts) }, 5*time.Second, 5*time.Millisecond)
	m.servers[0].notified("notifications/resources/list_changed")
	assert.Eventually(t, func() bool { return h.sawChange(ListResources) }, 5*time.Second, 5*time.Millisecond)
	m.servers[0].notified("notifications/progress")
}

func TestNewRefusesABadConfiguration(t *testing.T) {
	for want, servers := range map[string][]ServerConfig{
		"must be letters":             {{Label: "a b", URL: "http://x"}},
		"two mcp servers":             {{Label: "a", URL: "http://x"}, {Label: "a", URL: "http://y"}},
		"both a command and a URL":    {{Label: "a", URL: "http://x", Command: []string{"x"}}},
		"neither a command nor a URL": {{Label: "a"}},
		"":                            {{Label: "a", URL: "http://x"}},
	} {
		_, err := New(Config{Servers: servers})
		if want == "" {
			assert.NoError(t, err)
			continue
		}
		assert.ErrorContains(t, err, want)
	}
}

func TestSettledAndCloseHonourTheirContext(t *testing.T) {
	m, err := New(Config{Servers: []ServerConfig{stdioServer("hang")}, ProbeTimeout: time.Hour})
	require.NoError(t, err)
	m.Connect()
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	assert.False(t, m.Settled(ctx))
	assert.ErrorIs(t, m.Close(ctx), context.DeadlineExceeded)
	require.NoError(t, m.Close(context.Background()))
	assert.Equal(t, PhaseStopped, m.States()[0].Phase)
}

func TestHeaderAnnotationsAreValidated(t *testing.T) {
	for want, schema := range map[string]string{
		"":                                   `{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string","x-mcp-header":"B"}}}}}`,
		"not a header name token":            `{"properties":{"a":{"type":"string","x-mcp-header":"bad name"}}}`,
		"on a parameter of type":             `{"properties":{"a":{"type":"number","x-mcp-header":"A"}}}`,
		"used more than once":                `{"properties":{"a":{"type":"string","x-mcp-header":"A"},"b":{"type":"string","x-mcp-header":"a"}}}`,
		"reachable through properties alone": `{"properties":{"a":{"type":"array","items":{"type":"string","x-mcp-header":"A"}}}}`,
		"reachable through properties":       `{"anyOf":[{"properties":{"a":{"type":"string","x-mcp-header":"A"}}}]}`,
	} {
		hs, err := headerParams(json.RawMessage(schema))
		if want == "" {
			require.NoError(t, err)
			require.Len(t, hs, 1)
			tl := &tool{headers: hs}
			assert.Equal(t, map[string]string{"B": "x"}, tl.mirrored(json.RawMessage(`{"a":{"b":"x"}}`)))
			assert.Empty(t, tl.mirrored(json.RawMessage(`{"a":null}`)))
			assert.Nil(t, tl.mirrored(json.RawMessage(`not json`)))
			continue
		}
		assert.ErrorContains(t, err, want, schema)
	}
	hs, err := headerParams(nil)
	assert.NoError(t, err)
	assert.Nil(t, hs)
}

func TestHeaderValuesAreEncodedWhenTheyAreNotPlain(t *testing.T) {
	assert.Equal(t, "us-west1", headerValue("us-west1"))
	assert.Equal(t, "=?base64?IHBhZGRlZCA=?=", headerValue(" padded "))
	assert.Equal(t, "=?base64?bGluZTEKbGluZTI=?=", headerValue("line1\nline2"))
	assert.Equal(t, "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?=", headerValue("=?base64?literal?="))
}

func TestFiltersThatMatchNothingAreWarnings(t *testing.T) {
	cfg := stdioServer("legacy")
	cfg.AllowTools = []string{"echo", "typo"}
	cfg.DenyTools = []string{"gone"}
	cfg.ReadonlyTools = []string{"nothing"}
	m := up(t, (&host{}).config(cfg))
	st := ready(t, m)
	require.Len(t, st.Tools, 1)
	assert.Equal(t, "fs__echo", st.Tools[0].Name)
	assert.Equal(t, []string{
		`the allow filter "typo" matches no tool of the server`,
		`the deny filter "gone" matches no tool of the server`,
		`the read-only filter "nothing" matches no tool of the server`,
	}, st.Warnings)
}

func TestErrorsReadAsTheirCause(t *testing.T) {
	assert.Equal(t, "http status 502", (&HTTPError{Status: 502}).Error())
	assert.False(t, (&HTTPError{Status: 502}).notThisTransport())
	p := newPending()
	p.fail()
	assert.Nil(t, p.add(json.RawMessage(`1`)))
	p.deliver(&message{ID: json.RawMessage(`9`)})
	_, err := encode(nil, "x", make(chan int))
	assert.Error(t, err)
	_, err = encodeResponse(nil, make(chan int), nil)
	assert.Error(t, err)
	s := &session{client: &Config{}}
	assert.Nil(t, s.conn())
	s.close()
	_, err = s.request(context.Background(), "x", nil, "", nil)
	assert.ErrorIs(t, err, errClosed)
	assert.Equal(t, map[string]any{"name": "agentic-loop", "version": "0"}, s.clientInfo())
	_, err = startStdio(ServerConfig{Label: "x"}, nil, nil)
	assert.ErrorContains(t, err, "has no command")
}
