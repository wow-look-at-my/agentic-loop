// client.go holds MCP.

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sync"
	"time"

	agentic "github.com/wow-look-at-my/agentic-loop"
	"github.com/wow-look-at-my/agentic-loop/resources"
	"github.com/wow-look-at-my/go-containers/set"
)

// MCP is the client of every configured server.
type MCP struct {
	cfg     Config
	servers []*server

	mu      sync.Mutex
	started bool
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup
}

var labelPattern = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// New checks the configuration. It starts nothing.
func New(cfg Config) (*MCP, error) {
	m := &MCP{cfg: cfg}
	m.ctx, m.cancel = context.WithCancel(context.Background())
	labels := set.New[string]()
	for _, sc := range cfg.Servers {
		switch {
		case !labelPattern.MatchString(sc.Label):
			return nil, fmt.Errorf("mcp server label %q must be letters, digits, _ or -", sc.Label)
		case labels.Contains(sc.Label):
			return nil, fmt.Errorf("two mcp servers have the label %q", sc.Label)
		case len(sc.Command) > 0 && sc.URL != "":
			return nil, fmt.Errorf("mcp server %q has both a command and a URL", sc.Label)
		case len(sc.Command) == 0 && sc.URL == "":
			return nil, fmt.Errorf("mcp server %q has neither a command nor a URL", sc.Label)
		}
		labels.Add(sc.Label)
		s := &server{m: m, cfg: sc, settled: make(chan struct{}), relist: make(chan ListKind, 4)}
		s.state = ServerState{Label: sc.Label, Phase: PhaseIdle, Since: time.Now()}
		m.servers = append(m.servers, s)
	}
	return m, nil
}

// Connect starts every server on its own goroutine and returns at once.
func (m *MCP) Connect() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.started {
		return
	}
	m.started = true
	for _, s := range m.servers {
		s.start()
	}
}

// Close stops every server, all at once. ctx bounds the wait.
func (m *MCP) Close(ctx context.Context) error {
	m.cancel()
	done := make(chan struct{})
	go func() {
		m.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Settled waits until every server finished its first connect, ready or
// failed. It returns false when ctx ended first.
func (m *MCP) Settled(ctx context.Context) bool {
	for _, s := range m.servers {
		select {
		case <-s.settled:
		case <-ctx.Done():
			return false
		}
	}
	return true
}

// Tools is the tools of every ready server, in the configured order.
func (m *MCP) Tools() agentic.Tools {
	var out agentic.Tools
	for _, s := range m.servers {
		s.mu.Lock()
		for _, t := range s.tools {
			out = append(out, t)
		}
		s.mu.Unlock()
	}
	return out
}

// States is every server as of now, in the configured order.
func (m *MCP) States() []ServerState {
	out := make([]ServerState, 0, len(m.servers))
	for _, s := range m.servers {
		s.mu.Lock()
		out = append(out, s.state)
		s.mu.Unlock()
	}
	return out
}

func (m *MCP) find(label string) (*server, error) {
	for _, s := range m.servers {
		if s.cfg.Label == label {
			return s, nil
		}
	}
	return nil, fmt.Errorf("no mcp server has the label %q", label)
}

// Stop ends one server until Restart.
func (m *MCP) Stop(label string) error {
	s, err := m.find(label)
	if err != nil {
		return err
	}
	s.stop()
	return nil
}

// Restart connects one server again, from a stopped or any other phase.
func (m *MCP) Restart(label string) error {
	s, err := m.find(label)
	if err != nil {
		return err
	}
	s.stop()
	s.start()
	return nil
}

// server is one configured server and its connect loop.
type server struct {
	m   *MCP
	cfg ServerConfig

	mu      sync.Mutex
	state   ServerState
	sess    *session
	tools   []*tool
	prompts []Prompt

	settled    chan struct{}
	settleOnce sync.Once
	relist     chan ListKind

	runMu  sync.Mutex
	cancel context.CancelFunc
	ended  chan struct{}
}

func (s *server) session() *session {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.sess
}

func (s *server) start() {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	if s.cancel != nil || s.m.ctx.Err() != nil {
		return
	}
	ctx, cancel := context.WithCancel(s.m.ctx)
	s.cancel = cancel
	s.ended = make(chan struct{})
	s.m.wg.Add(1)
	go func(ended chan struct{}) {
		defer s.m.wg.Done()
		defer close(ended)
		s.run(ctx)
	}(s.ended)
}

func (s *server) stop() {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	if s.cancel == nil {
		return
	}
	s.cancel()
	<-s.ended
	s.cancel = nil
}

// set changes the state and tells the host.
func (s *server) set(change func(st *ServerState)) {
	s.mu.Lock()
	change(&s.state)
	st := s.state
	s.mu.Unlock()
	if s.m.cfg.OnServerState != nil {
		s.m.cfg.OnServerState(st)
	}
}

func (s *server) phase(p Phase, err error) {
	s.set(func(st *ServerState) {
		st.Phase, st.Since = p, time.Now()
		// A new connect keeps the last failure, so a server that retries still says why.
		if p != PhaseConnecting {
			st.Err = err
		}
		if p == PhaseFailed {
			st.Attempts++
		}
		if p != PhaseReady {
			st.Tools, st.Prompts = nil, 0
		}
	})
}

func (s *server) delay(ctx context.Context) bool {
	d := s.m.cfg.RestartDelay
	if d <= 0 {
		d = DefaultRestartDelay
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// run connects, serves and connects again, on a fixed delay, with no cap.
// A capped loop stops in silence and leaves a broken server nobody sees.
func (s *server) run(ctx context.Context) {
	defer s.settleOnce.Do(func() { close(s.settled) })
	for {
		s.phase(PhaseConnecting, nil)
		err := s.connectAndServe(ctx)
		s.mu.Lock()
		s.sess, s.tools, s.prompts = nil, nil, nil
		s.mu.Unlock()
		if ctx.Err() != nil {
			s.phase(PhaseStopped, nil)
			return
		}
		s.phase(PhaseFailed, err)
		s.settleOnce.Do(func() { close(s.settled) })
		if !s.delay(ctx) {
			s.phase(PhaseStopped, nil)
			return
		}
	}
}

func (s *server) connectAndServe(ctx context.Context) error {
	sess, err := connect(ctx, s.cfg, &s.m.cfg, s.notified)
	if err != nil {
		return err
	}
	defer sess.close()
	tools, excluded, warnings, err := s.loadTools(ctx, sess)
	if err != nil {
		return err
	}
	prompts, err := loadPrompts(ctx, sess)
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.sess, s.tools, s.prompts = sess, tools, prompts
	s.mu.Unlock()
	s.set(func(st *ServerState) {
		st.Phase, st.Err, st.Attempts, st.Since = PhaseReady, nil, 0, time.Now()
		st.Transport, st.Version = sess.conn().name(), sess.rev.version
		st.ServerName, st.ServerVersion = sess.serverName, sess.serverVer
		st.Tools, st.Excluded, st.Prompts = infos(tools), excluded, len(prompts)
		st.Warnings = append(append([]string{}, sess.warnings...), warnings...)
	})
	s.settleOnce.Do(func() { close(s.settled) })

	listenCtx, stopListen := context.WithCancel(ctx)
	defer stopListen()
	go s.listen(listenCtx, sess)
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-sess.conn().done():
			return sess.conn().cause()
		case kind := <-s.relist:
			s.reload(ctx, sess, kind)
		}
	}
}

func infos(tools []*tool) []ToolInfo {
	out := make([]ToolInfo, 0, len(tools))
	for _, t := range tools {
		out = append(out, t.info())
	}
	return out
}

func (s *server) loadTools(ctx context.Context, sess *session) ([]*tool, []ExcludedTool, []string, error) {
	if !sess.has("tools") {
		return nil, nil, nil, nil
	}
	var wires []wireTool
	err := listAll(ctx, sess, "tools/list", "tools", func(raw json.RawMessage) error {
		var w wireTool
		if err := json.Unmarshal(raw, &w); err != nil {
			return fmt.Errorf("bad tools/list entry: %w", err)
		}
		wires = append(wires, w)
		return nil
	})
	if err != nil {
		return nil, nil, nil, err
	}
	tools, excluded, warnings := buildTools(s, sess, wires)
	return tools, excluded, warnings, nil
}

// notified hears a notification of the server.
func (s *server) notified(method string) {
	var kind ListKind
	switch method {
	case "notifications/tools/list_changed":
		kind = ListTools
	case "notifications/prompts/list_changed":
		kind = ListPrompts
	case "notifications/resources/list_changed":
		kind = ListResources
	default:
		return
	}
	select {
	case s.relist <- kind:
	default:
	}
}

// reload reads a changed list again. A run in flight keeps the tools it started with.
func (s *server) reload(ctx context.Context, sess *session, kind ListKind) {
	switch kind {
	case ListTools:
		tools, excluded, warnings, err := s.loadTools(ctx, sess)
		if err != nil {
			s.set(func(st *ServerState) {
				st.Warnings = append(st.Warnings, "the tool list changed and could not be read again: "+err.Error())
			})
			return
		}
		s.mu.Lock()
		s.tools = tools
		s.mu.Unlock()
		s.set(func(st *ServerState) {
			st.Tools, st.Excluded = infos(tools), excluded
			st.Warnings = append(append([]string{}, sess.warnings...), warnings...)
		})
	case ListPrompts:
		prompts, err := loadPrompts(ctx, sess)
		if err != nil {
			s.set(func(st *ServerState) {
				st.Warnings = append(st.Warnings, "the prompt list changed and could not be read again: "+err.Error())
			})
			return
		}
		s.mu.Lock()
		s.prompts = prompts
		s.mu.Unlock()
		s.set(func(st *ServerState) { st.Prompts = len(prompts) })
	}
	if s.m.cfg.OnListChanged != nil {
		s.m.cfg.OnListChanged(s.cfg.Label, kind)
	}
}

// listen keeps the stream of change notifications open.
func (s *server) listen(ctx context.Context, sess *session) {
	c := sess.conn()
	if sess.rev.handshake {
		// stdio and HTTP+SSE deliver notifications on the stream they already hold.
		h, ok := c.(*httpConn)
		for ok && h.listen(ctx) && s.delay(ctx) {
		}
		return
	}
	filter := map[string]any{}
	for _, capability := range []string{"tools", "prompts", "resources"} {
		if sess.listChanged(capability) {
			filter[capability+"ListChanged"] = true
		}
	}
	if len(filter) == 0 {
		return
	}
	for {
		info := sess.info("", nil)
		params := map[string]any{"_meta": sess.meta(sess.rev.version), "notifications": filter}
		m, err := c.call(ctx, "subscriptions/listen", params, info)
		if ctx.Err() != nil {
			return
		}
		if err == nil && m.Error != nil {
			s.set(func(st *ServerState) {
				st.Warnings = append(st.Warnings, "the server refused subscriptions/listen, so a change to its lists is not seen: "+m.Error.Error())
			})
			return
		}
		if !s.delay(ctx) {
			return
		}
	}
}

// Sources is one resource source for each configured server.
func (m *MCP) Sources() []resources.ResourceSource {
	out := make([]resources.ResourceSource, 0, len(m.servers))
	for _, s := range m.servers {
		out = append(out, source{s})
	}
	return out
}

type source struct{ s *server }

func (r source) ID() string {
	if r.s.cfg.ID != "" {
		return r.s.cfg.ID
	}
	return r.s.cfg.Label
}

func (r source) Name() string { return r.s.cfg.Label }

var errNotConnected = errors.New("the mcp server is not connected")

func (r source) List(ctx context.Context, max int) ([]resources.Resource, bool, error) {
	sess := r.s.session()
	if sess == nil {
		return nil, false, errNotConnected
	}
	if !sess.has("resources") {
		return nil, false, nil
	}
	var out []resources.Resource
	stop := errors.New("full")
	err := listAll(ctx, sess, "resources/list", "resources", func(raw json.RawMessage) error {
		if len(out) >= max {
			return stop
		}
		var w struct {
			URI      string `json:"uri"`
			Name     string `json:"name"`
			Title    string `json:"title"`
			MimeType string `json:"mimeType"`
		}
		if err := json.Unmarshal(raw, &w); err != nil {
			return err
		}
		out = append(out, resources.Resource{URI: w.URI, Name: w.Name, Title: w.Title, MimeType: w.MimeType})
		return nil
	})
	if errors.Is(err, stop) {
		return out, true, nil
	}
	return out, false, err
}

func (r source) Read(ctx context.Context, uri string) ([]resources.ResourceContent, error) {
	sess := r.s.session()
	if sess == nil {
		return nil, errNotConnected
	}
	raw, err := sess.request(ctx, "resources/read", map[string]any{"uri": uri}, uri, nil)
	if err != nil {
		return nil, err
	}
	var res struct {
		Contents []struct {
			URI      string `json:"uri"`
			MimeType string `json:"mimeType"`
			Text     string `json:"text"`
			Blob     string `json:"blob"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("bad resources/read result: %w", err)
	}
	out := make([]resources.ResourceContent, 0, len(res.Contents))
	for _, c := range res.Contents {
		out = append(out, resources.ResourceContent{URI: c.URI, Text: c.Text, Blob: c.Blob, MimeType: c.MimeType})
	}
	return out, nil
}

// PromptArgument is one argument a prompt takes.
type PromptArgument struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Required    bool   `json:"required"`
}

// Prompt is one prompt a server offers. A prompt is the user's to run, so it
// is not a tool.
type Prompt struct {
	// Server is the label of the server that offers it.
	Server      string           `json:"-"`
	Name        string           `json:"name"`
	Title       string           `json:"title"`
	Description string           `json:"description"`
	Arguments   []PromptArgument `json:"arguments"`
}

// PromptMessage is one message of a prompt. Text is its text blocks joined.
type PromptMessage struct {
	Role  string
	Text  string
	Parts []agentic.ToolContentPart
}

// PromptResult is a prompt with its arguments filled in.
type PromptResult struct {
	Description string
	Messages    []PromptMessage
}

func loadPrompts(ctx context.Context, sess *session) ([]Prompt, error) {
	if !sess.has("prompts") {
		return nil, nil
	}
	var out []Prompt
	err := listAll(ctx, sess, "prompts/list", "prompts", func(raw json.RawMessage) error {
		p := Prompt{Server: sess.cfg.Label}
		if err := json.Unmarshal(raw, &p); err != nil {
			return fmt.Errorf("bad prompts/list entry: %w", err)
		}
		out = append(out, p)
		return nil
	})
	return out, err
}

// Prompts is the prompts of every ready server, in the configured order.
func (m *MCP) Prompts() []Prompt {
	var out []Prompt
	for _, s := range m.servers {
		s.mu.Lock()
		out = append(out, s.prompts...)
		s.mu.Unlock()
	}
	return out
}

// GetPrompt asks a server for one prompt with its arguments filled in.
func (m *MCP) GetPrompt(ctx context.Context, label, name string, args map[string]string) (*PromptResult, error) {
	s, err := m.find(label)
	if err != nil {
		return nil, err
	}
	sess := s.session()
	if sess == nil {
		return nil, fmt.Errorf("mcp server %q is not connected", label)
	}
	params := map[string]any{"name": name}
	if len(args) > 0 {
		params["arguments"] = args
	}
	raw, err := sess.request(ctx, "prompts/get", params, name, nil)
	if err != nil {
		return nil, fmt.Errorf("mcp server %q prompts/get %q: %w", label, name, err)
	}
	var res struct {
		Description string `json:"description"`
		Messages    []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("bad prompts/get result: %w", err)
	}
	out := &PromptResult{Description: res.Description}
	for _, msg := range res.Messages {
		// A content is one block. Some servers send a list of blocks.
		var list []wireBlock
		if json.Unmarshal(msg.Content, &list) != nil {
			var one wireBlock
			if err := json.Unmarshal(msg.Content, &one); err != nil {
				return nil, fmt.Errorf("bad prompts/get message: %w", err)
			}
			list = []wireBlock{one}
		}
		pm := PromptMessage{Role: msg.Role}
		pm.Text, pm.Parts = blocks(list)
		out.Messages = append(out.Messages, pm)
	}
	return out, nil
}
