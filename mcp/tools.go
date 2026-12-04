// tools.go holds wireTool.

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"regexp"
	"strconv"
	"strings"
	"time"

	agentic "github.com/wow-look-at-my/agentic-loop"
	"github.com/wow-look-at-my/go-containers/set"
)

// wireTool is one tools/list entry.
type wireTool struct {
	Name         string          `json:"name"`
	Title        string          `json:"title"`
	Description  string          `json:"description"`
	InputSchema  json.RawMessage `json:"inputSchema"`
	OutputSchema json.RawMessage `json:"outputSchema"`
	Annotations  *struct {
		ReadOnlyHint    *bool `json:"readOnlyHint"`
		DestructiveHint *bool `json:"destructiveHint"`
		IdempotentHint  *bool `json:"idempotentHint"`
		OpenWorldHint   *bool `json:"openWorldHint"`
	} `json:"annotations"`
}

// providerName is the tool name every supported provider accepts.
var providerName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// tool is one server tool as an agentic.Tool.
type tool struct {
	srv  *server
	wire wireTool
	decl agentic.ToolDecl
	// headers maps a top-level-reachable argument path to its Mcp-Param header name.
	headers []headerParam
}

type headerParam struct {
	path []string
	name string
}

func (t *tool) Decl() agentic.ToolDecl { return t.decl }

// listAll reads every page of a list method.
func listAll(ctx context.Context, s *session, method, field string, each func(json.RawMessage) error) error {
	cursor := ""
	for {
		params := map[string]any{}
		if cursor != "" {
			params["cursor"] = cursor
		}
		raw, err := s.request(ctx, method, params, "", nil)
		if err != nil {
			return fmt.Errorf("%s: %w", method, err)
		}
		var page map[string]json.RawMessage
		if err := json.Unmarshal(raw, &page); err != nil {
			return fmt.Errorf("bad %s result: %w", method, err)
		}
		var items []json.RawMessage
		if err := json.Unmarshal(page[field], &items); err != nil && len(page[field]) > 0 {
			return fmt.Errorf("bad %s result: %w", method, err)
		}
		for _, it := range items {
			if err := each(it); err != nil {
				return err
			}
		}
		var next string
		_ = json.Unmarshal(page["nextCursor"], &next)
		if next == "" || next == cursor {
			return nil
		}
		cursor = next
	}
}

func matchesAny(patterns []string, name string, used set.Set[string]) bool {
	hit := false
	for _, p := range patterns {
		if ok, _ := path.Match(p, name); ok || p == name {
			used.Add(p)
			hit = true
		}
	}
	return hit
}

// buildTools turns a server's list into the offered tools, the excluded ones
// and the warnings.
func buildTools(srv *server, s *session, wires []wireTool) (tools []*tool, excluded []ExcludedTool, warnings []string) {
	cfg := srv.cfg
	used := set.New[string]()
	seen := set.New[string]()
	mirror := !s.rev.handshake && s.conn().name() == "streamable-http"
	for _, w := range wires {
		if len(cfg.AllowTools) > 0 && !matchesAny(cfg.AllowTools, w.Name, used) {
			continue
		}
		if matchesAny(cfg.DenyTools, w.Name, used) {
			continue
		}
		name := cfg.Label + Separator + w.Name
		exclude := func(reason string) {
			excluded = append(excluded, ExcludedTool{Name: w.Name, Reason: reason})
		}
		if !providerName.MatchString(name) {
			exclude(fmt.Sprintf("the advertised name %q is not one a provider accepts (letters, digits, _ and -, at most 64 characters)", name))
			continue
		}
		if seen.Contains(w.Name) {
			exclude("the server lists this name more than once")
			continue
		}
		seen.Add(w.Name)
		t := &tool{srv: srv, wire: w}
		if mirror {
			hs, err := headerParams(w.InputSchema)
			if err != nil {
				exclude("bad x-mcp-header annotation: " + err.Error())
				continue
			}
			t.headers = hs
		}
		readonly := matchesAny(cfg.ReadonlyTools, w.Name, used)
		t.decl = agentic.ToolDecl{
			Name:        name,
			Description: w.Description,
			InputSchema: w.InputSchema,
			Readonly:    readonly,
			// The other facts are the server's own claim.
			Unvouched: !readonly,
		}
		if a := w.Annotations; a != nil {
			t.decl.Destructive = a.DestructiveHint
			t.decl.OpenWorld = a.OpenWorldHint
			t.decl.Idempotent = a.IdempotentHint != nil && *a.IdempotentHint
		}
		tools = append(tools, t)
	}
	for _, f := range []struct {
		kind     string
		patterns []string
	}{{"allow", cfg.AllowTools}, {"deny", cfg.DenyTools}, {"read-only", cfg.ReadonlyTools}} {
		for _, p := range f.patterns {
			if !used.Contains(p) {
				warnings = append(warnings, fmt.Sprintf("the %s filter %q matches no tool of the server", f.kind, p))
			}
		}
	}
	return tools, excluded, warnings
}

func (t *tool) info() ToolInfo {
	a := t.wire.Annotations
	return ToolInfo{
		Name: t.decl.Name, Tool: t.wire.Name, Title: t.wire.Title, Description: t.wire.Description,
		OutputSchema:   t.wire.OutputSchema,
		ClaimsReadonly: a != nil && a.ReadOnlyHint != nil && *a.ReadOnlyHint,
		Readonly:       t.decl.Readonly,
	}
}

var headerToken = regexp.MustCompile("^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")

// headerParams finds the x-mcp-header annotations of a schema. An annotation
// that breaks a rule of the specification makes the whole tool invalid.
func headerParams(schema json.RawMessage) ([]headerParam, error) {
	var root any
	if len(schema) == 0 || json.Unmarshal(schema, &root) != nil {
		return nil, nil
	}
	var out []headerParam
	names := set.New[string]()
	var walk func(node any, p []string, static bool) error
	walk = func(node any, p []string, static bool) error {
		switch n := node.(type) {
		case []any:
			for _, v := range n {
				if err := walk(v, p, false); err != nil {
					return err
				}
			}
		case map[string]any:
			if h, ok := n["x-mcp-header"]; ok {
				name, _ := h.(string)
				typ, _ := n["type"].(string)
				switch {
				case !static || len(p) == 0:
					return errors.New("the annotation is not on a property reachable through properties alone")
				case !headerToken.MatchString(name):
					return fmt.Errorf("%q is not a header name token", name)
				case typ != "string" && typ != "integer" && typ != "boolean":
					return fmt.Errorf("%q is on a parameter of type %q", name, typ)
				case names.Contains(strings.ToLower(name)):
					return fmt.Errorf("%q is used more than once", name)
				}
				names.Add(strings.ToLower(name))
				out = append(out, headerParam{path: append([]string{}, p...), name: name})
			}
			for k, v := range n {
				if k == "properties" && static {
					props, _ := v.(map[string]any)
					for prop, sub := range props {
						if err := walk(sub, append(p, prop), true); err != nil {
							return err
						}
					}
					continue
				}
				if err := walk(v, p, false); err != nil {
					return err
				}
			}
		}
		return nil
	}
	if err := walk(root, nil, true); err != nil {
		return nil, err
	}
	return out, nil
}

// mirrored reads the header values of one call's arguments.
func (t *tool) mirrored(args json.RawMessage) map[string]string {
	if len(t.headers) == 0 {
		return nil
	}
	var root any
	dec := json.NewDecoder(strings.NewReader(string(args)))
	dec.UseNumber()
	if dec.Decode(&root) != nil {
		return nil
	}
	out := map[string]string{}
	for _, h := range t.headers {
		v := root
		for _, key := range h.path {
			obj, _ := v.(map[string]any)
			v = obj[key]
		}
		switch x := v.(type) {
		case string:
			out[h.name] = x
		case bool:
			out[h.name] = strconv.FormatBool(x)
		case json.Number:
			out[h.name] = x.String()
		}
	}
	return out
}

// wireBlock is one content block of a result.
type wireBlock struct {
	Type        string `json:"type"`
	Text        string `json:"text"`
	Data        string `json:"data"`
	MimeType    string `json:"mimeType"`
	URI         string `json:"uri"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Resource    *struct {
		URI      string `json:"uri"`
		MimeType string `json:"mimeType"`
		Text     string `json:"text"`
		Blob     string `json:"blob"`
	} `json:"resource"`
}

// blocks splits content into the model's text and the host's parts.
func blocks(content []wireBlock) (string, []agentic.ToolContentPart) {
	var text []string
	var parts []agentic.ToolContentPart
	for _, b := range content {
		switch b.Type {
		case "text":
			text = append(text, b.Text)
		case "resource":
			p := agentic.ToolContentPart{Type: b.Type}
			if r := b.Resource; r != nil {
				p.URI, p.MimeType, p.Text, p.Data = r.URI, r.MimeType, r.Text, r.Blob
				if r.Text != "" {
					text = append(text, r.Text)
				}
			}
			parts = append(parts, p)
		default:
			parts = append(parts, agentic.ToolContentPart{
				Type: b.Type, Data: b.Data, MimeType: b.MimeType, URI: b.URI, Name: b.Name, Description: b.Description,
			})
		}
	}
	return strings.Join(text, "\n"), parts
}

// Execute runs tools/call. A Go error is a transport failure. Every answer of
// the server, a refusal included, is a result for the model.
func (t *tool) Execute(ctx context.Context, args json.RawMessage) (agentic.ToolResult, error) {
	label, name := t.srv.cfg.Label, t.wire.Name
	s := t.srv.session()
	if s == nil {
		return agentic.ToolResult{}, fmt.Errorf("mcp server %q is not connected", label)
	}
	timeout := t.srv.cfg.CallTimeout
	if timeout <= 0 {
		timeout = DefaultCallTimeout
	}
	if len(args) == 0 {
		args = json.RawMessage(`{}`)
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	start := time.Now()
	raw, err := s.request(callCtx, "tools/call", map[string]any{"name": name, "arguments": args}, name, t.mirrored(args))
	var rpc *RPCError
	switch {
	case errors.As(err, &rpc):
		return agentic.ToolResult{Content: rpc.Error(), IsError: true}, nil
	case err != nil && ctx.Err() != nil:
		return agentic.ToolResult{}, ctx.Err()
	case err != nil && callCtx.Err() != nil:
		return agentic.ToolResult{}, fmt.Errorf("mcp server %q did not answer tools/call %q within %s", label, name, time.Since(start).Round(time.Second))
	case err != nil:
		// The client cannot know how far the server got, so it does not say the call failed.
		return agentic.ToolResult{}, fmt.Errorf("mcp server %q: %v during tools/call %q. The call may or may not have taken effect.", label, err, name)
	}
	var r struct {
		Content    []wireBlock     `json:"content"`
		Structured json.RawMessage `json:"structuredContent"`
		IsError    bool            `json:"isError"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return agentic.ToolResult{}, fmt.Errorf("mcp server %q sent a bad tools/call result for %q: %w", label, name, err)
	}
	res := agentic.ToolResult{IsError: r.IsError, Structured: r.Structured}
	res.Content, res.Parts = blocks(r.Content)
	if res.Content == "" && len(r.Structured) > 0 {
		res.Content = string(r.Structured)
	}
	if res.Content == "" && len(res.Parts) > 0 {
		var kinds []string
		for _, p := range res.Parts {
			kind := p.Type
			if p.URI != "" {
				kind += " " + p.URI
			}
			kinds = append(kinds, kind)
		}
		res.Content = "The tool returned no text. It returned these blocks, which the user sees: " + strings.Join(kinds, ", ")
	}
	return res, nil
}
