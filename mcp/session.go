// session.go holds revision.

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync/atomic"
	"time"
)

// revision is what one published protocol revision supports.
type revision struct {
	version string
	// handshake means the revision opens with initialize and holds a session.
	handshake bool
	// versionHeader means HTTP requests carry MCP-Protocol-Version.
	versionHeader bool
}

// revisions is every published revision, newest first.
var revisions = []revision{
	{version: "2026-07-28", versionHeader: true},
	{version: "2025-11-25", handshake: true, versionHeader: true},
	{version: "2025-06-18", handshake: true, versionHeader: true},
	{version: "2025-03-26", handshake: true},
	{version: "2024-11-05", handshake: true},
}

func knownVersions(handshake bool) []string {
	var out []string
	for _, r := range revisions {
		if r.handshake == handshake {
			out = append(out, r.version)
		}
	}
	return out
}

func findRevision(version string) (revision, bool) {
	for _, r := range revisions {
		if r.version == version {
			return r, true
		}
	}
	return revision{}, false
}

// pickVersion is the newest revision of one era that the server lists.
func pickVersion(supported []string, handshake bool) (string, bool) {
	for _, v := range knownVersions(handshake) {
		if slices.Contains(supported, v) {
			return v, true
		}
	}
	return "", false
}

const metaPrefix = "io.modelcontextprotocol/"

// session is one negotiated connection to one server.
type session struct {
	cfg    ServerConfig
	client *Config
	box    atomic.Pointer[connBox]

	rev          revision
	caps         map[string]json.RawMessage
	serverName   string
	serverVer    string
	warnings     []string
	notification func(method string)
}

type connBox struct{ c conn }

func (s *session) conn() conn {
	if b := s.box.Load(); b != nil {
		return b.c
	}
	return nil
}

func (s *session) close() {
	if c := s.conn(); c != nil {
		c.close()
	}
}

func (s *session) capabilities() map[string]any {
	caps := map[string]any{}
	if s.client.Roots != nil {
		caps["roots"] = map[string]any{}
	}
	if s.client.Elicit != nil {
		caps["elicitation"] = map[string]any{}
	}
	if s.client.Sample != nil {
		caps["sampling"] = map[string]any{}
	}
	return caps
}

func (s *session) clientInfo() map[string]any {
	name, version := s.client.ClientName, s.client.ClientVersion
	if name == "" {
		name = "agentic-loop"
	}
	if version == "" {
		version = "0"
	}
	return map[string]any{"name": name, "version": version}
}

func (s *session) meta(version string) map[string]any {
	return map[string]any{
		metaPrefix + "protocolVersion":    version,
		metaPrefix + "clientInfo":         s.clientInfo(),
		metaPrefix + "clientCapabilities": s.capabilities(),
	}
}

func (s *session) info(name string, headers map[string]string) callInfo {
	info := callInfo{name: name, params: headers, modern: !s.rev.handshake}
	if s.rev.versionHeader {
		info.version = s.rev.version
	}
	return info
}

// has reports whether the server declared a capability.
func (s *session) has(capability string) bool {
	_, ok := s.caps[capability]
	return ok
}

// listChanged reports whether the server says it announces changes to a list.
func (s *session) listChanged(capability string) bool {
	var c struct {
		ListChanged bool `json:"listChanged"`
	}
	_ = json.Unmarshal(s.caps[capability], &c)
	return c.ListChanged
}

// inbound handles what the server sends unasked.
func (s *session) inbound(m *message) {
	switch {
	case m.isNotification():
		if s.notification != nil {
			s.notification(m.Method)
		}
	case m.isRequest():
		// A server of the handshake era asks the client directly.
		go func() {
			c := s.conn()
			if c == nil {
				return
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			go func() {
				select {
				case <-c.done():
					cancel()
				case <-ctx.Done():
				}
			}()
			result, err := s.answer(ctx, m.Method, m.Params)
			if err != nil {
				_ = c.respond(ctx, m.ID, nil, &RPCError{Code: codeMethodNotFound, Message: err.Error()})
				return
			}
			_ = c.respond(ctx, m.ID, result, nil)
		}()
	}
}

// answer runs the host's callback for one request of a server.
func (s *session) answer(ctx context.Context, method string, params json.RawMessage) (any, error) {
	switch {
	case method == "ping":
		return map[string]any{}, nil
	case method == "roots/list" && s.client.Roots != nil:
		roots, err := s.client.Roots(ctx)
		if err != nil {
			return nil, err
		}
		if roots == nil {
			roots = []Root{}
		}
		return map[string]any{"roots": roots}, nil
	case method == "elicitation/create" && s.client.Elicit != nil:
		var p struct {
			Mode            string          `json:"mode"`
			Message         string          `json:"message"`
			RequestedSchema json.RawMessage `json:"requestedSchema"`
			URL             string          `json:"url"`
		}
		if err := json.Unmarshal(params, &p); err != nil {
			return nil, fmt.Errorf("bad elicitation request: %w", err)
		}
		if p.Mode == "" {
			p.Mode = "form"
		}
		return s.client.Elicit(ctx, ElicitRequest{Server: s.cfg.Label, Mode: p.Mode, Message: p.Message, RequestedSchema: p.RequestedSchema, URL: p.URL})
	case method == "sampling/createMessage" && s.client.Sample != nil:
		return s.client.Sample(ctx, SamplingRequest{Server: s.cfg.Label, Params: params})
	}
	return nil, fmt.Errorf("this client did not declare support for %s", method)
}

// request makes one call and returns its result. A *RPCError is the server's
// own refusal. Any other error is a transport failure.
func (s *session) request(ctx context.Context, method string, params map[string]any, name string, headers map[string]string) (json.RawMessage, error) {
	c := s.conn()
	if c == nil {
		return nil, errClosed
	}
	p := maps.Clone(params)
	if p == nil {
		p = map[string]any{}
	}
	for round := 0; ; round++ {
		if !s.rev.handshake {
			p["_meta"] = s.meta(s.rev.version)
		}
		m, err := c.call(ctx, method, p, s.info(name, headers))
		if err != nil {
			return nil, err
		}
		if m.Error != nil {
			return nil, m.Error
		}
		if s.rev.handshake {
			return m.Result, nil
		}
		var r struct {
			ResultType    string `json:"resultType"`
			InputRequests map[string]struct {
				Method string          `json:"method"`
				Params json.RawMessage `json:"params"`
			} `json:"inputRequests"`
			RequestState *string `json:"requestState"`
		}
		if json.Unmarshal(m.Result, &r) != nil || r.ResultType != "input_required" {
			return m.Result, nil
		}
		if round+1 >= MaxInputRounds {
			return nil, &RPCError{Code: -32603, Message: fmt.Sprintf("mcp server %q asked for input %d times on %s without an answer; the client stops there", s.cfg.Label, MaxInputRounds, method)}
		}
		responses := map[string]any{}
		for key, in := range r.InputRequests {
			res, err := s.answer(ctx, in.Method, in.Params)
			if err != nil {
				return nil, &RPCError{Code: -32603, Message: fmt.Sprintf("mcp server %q asked for %s: %v", s.cfg.Label, in.Method, err)}
			}
			responses[key] = res
		}
		p["inputResponses"] = responses
		if r.RequestState != nil {
			p["requestState"] = *r.RequestState
		} else {
			delete(p, "requestState")
		}
	}
}

// connect opens a transport and finds which revision the server speaks.
func connect(ctx context.Context, cfg ServerConfig, client *Config, notification func(string)) (*session, error) {
	s := &session{cfg: cfg, client: client, notification: notification}
	var err error
	if len(cfg.Command) > 0 {
		err = s.connectStdio(ctx)
	} else {
		err = s.connectHTTP(ctx)
	}
	if err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}

type callResult struct {
	m   *message
	err error
}

func (s *session) async(ctx context.Context, c conn, method string, params any, info callInfo) chan callResult {
	ch := make(chan callResult, 1)
	go func() {
		m, err := c.call(ctx, method, params, info)
		ch <- callResult{m, err}
	}()
	return ch
}

func (s *session) discoverParams() map[string]any {
	return map[string]any{"_meta": s.meta(revisions[0].version)}
}

func (s *session) initializeParams() map[string]any {
	return map[string]any{
		"protocolVersion": knownVersions(true)[0],
		"capabilities":    s.capabilities(),
		"clientInfo":      s.clientInfo(),
	}
}

func (s *session) connectStdio(ctx context.Context) error {
	c, err := startStdio(s.cfg, s.inbound, func(line string) {
		if s.client.OnStderr != nil {
			s.client.OnStderr(s.cfg.Label, line)
		}
	})
	if err != nil {
		return err
	}
	s.box.Store(&connBox{c})

	probeCtx, cancelProbe := context.WithCancel(ctx)
	defer cancelProbe()
	probe := s.async(probeCtx, c, "server/discover", s.discoverParams(), callInfo{})
	timeout := s.client.ProbeTimeout
	if timeout <= 0 {
		timeout = DefaultProbeTimeout
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	// A slow server can answer the probe after the handshake was sent.
	var handshake chan callResult
	for {
		select {
		case r := <-probe:
			probe = nil
			if r.err != nil {
				if handshake == nil {
					return r.err
				}
				continue
			}
			modern, err := s.readDiscover(r.m)
			if err != nil {
				return err
			}
			if modern {
				return nil
			}
			if handshake == nil {
				handshake = s.async(ctx, c, "initialize", s.initializeParams(), callInfo{})
			}
		case <-timer.C:
			if handshake == nil {
				handshake = s.async(ctx, c, "initialize", s.initializeParams(), callInfo{})
			}
		case r := <-handshake:
			if r.err != nil {
				return r.err
			}
			return s.readInitialize(ctx, c, r.m)
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// readDiscover reads the answer to the probe. It returns false for a server
// of the handshake era.
func (s *session) readDiscover(m *message) (modern bool, err error) {
	var supported []string
	switch {
	case m.Error != nil && m.Error.Code == codeUnsupportedVersion:
		supported = m.Error.supportedVersions()
	case m.Error != nil && m.Error.modern():
		return false, fmt.Errorf("server refused the probe: %w", m.Error)
	case m.Error != nil:
		return false, nil
	default:
		var d struct {
			SupportedVersions []string                   `json:"supportedVersions"`
			Capabilities      map[string]json.RawMessage `json:"capabilities"`
			Meta              map[string]json.RawMessage `json:"_meta"`
		}
		if json.Unmarshal(m.Result, &d) != nil || len(d.SupportedVersions) == 0 {
			return false, nil
		}
		supported = d.SupportedVersions
		s.caps = d.Capabilities
		s.readServerInfo(d.Meta[metaPrefix+"serverInfo"])
	}
	if v, ok := pickVersion(supported, false); ok {
		s.rev, _ = findRevision(v)
		return true, nil
	}
	if _, ok := pickVersion(supported, true); ok {
		return false, nil
	}
	return false, fmt.Errorf("no protocol version in common: the server supports %s, this client supports %s",
		strings.Join(supported, ", "), strings.Join(append(knownVersions(false), knownVersions(true)...), ", "))
}

func (s *session) readServerInfo(raw json.RawMessage) {
	var info struct {
		Name    string `json:"name"`
		Version string `json:"version"`
	}
	_ = json.Unmarshal(raw, &info)
	s.serverName, s.serverVer = info.Name, info.Version
}

// readInitialize finishes the handshake.
func (s *session) readInitialize(ctx context.Context, c conn, m *message) error {
	if m.Error != nil {
		return fmt.Errorf("server refused initialize: %w", m.Error)
	}
	var r struct {
		ProtocolVersion string                     `json:"protocolVersion"`
		Capabilities    map[string]json.RawMessage `json:"capabilities"`
		ServerInfo      json.RawMessage            `json:"serverInfo"`
	}
	if err := json.Unmarshal(m.Result, &r); err != nil {
		return fmt.Errorf("bad initialize result: %w", err)
	}
	rev, ok := findRevision(r.ProtocolVersion)
	if !ok || !rev.handshake {
		return fmt.Errorf("server answered initialize with protocol version %q; this client supports %s",
			r.ProtocolVersion, strings.Join(knownVersions(true), ", "))
	}
	s.rev, s.caps = rev, r.Capabilities
	if h, ok := c.(*httpConn); ok && rev.versionHeader {
		h.version.Store(&rev.version)
	}
	s.readServerInfo(r.ServerInfo)
	return c.notify(ctx, "notifications/initialized", nil)
}

func (s *session) connectHTTP(ctx context.Context) error {
	c := newHTTPConn(s.cfg, s.inbound)
	s.box.Store(&connBox{c})
	probe := callInfo{modern: true, version: revisions[0].version}
	m, err := c.call(ctx, "server/discover", s.discoverParams(), probe)
	var herr *HTTPError
	switch {
	case errors.As(err, &herr) && herr.notThisTransport():
	case err != nil:
		return err
	default:
		modern, err := s.readDiscover(m)
		if err != nil || modern {
			return err
		}
	}
	m, err = c.call(ctx, "initialize", s.initializeParams(), callInfo{})
	if err == nil {
		return s.readInitialize(ctx, c, m)
	}
	if !errors.As(err, &herr) || !herr.notThisTransport() {
		return err
	}
	sse, sseErr := dialSSE(ctx, s.cfg, s.inbound)
	if sseErr != nil {
		return fmt.Errorf("the endpoint answered neither Streamable HTTP (%v) nor HTTP+SSE (%v)", err, sseErr)
	}
	s.box.Store(&connBox{sse})
	m, err = sse.call(ctx, "initialize", s.initializeParams(), callInfo{})
	if err != nil {
		return err
	}
	s.warnings = append(s.warnings, "the server speaks HTTP+SSE, deprecated since MCP 2025-03-26 and scheduled for removal; ask its author for a Streamable HTTP endpoint")
	return s.readInitialize(ctx, sse, m)
}
