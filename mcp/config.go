// Package mcp is a Model Context Protocol client. It gives a host the tools,
// the resources and the prompts of each configured server.
package mcp

import (
	"context"
	"encoding/json"
	"net/http"
	"time"
)

// Separator joins a server label and a tool name. The sub-agent grant logic resolves a bare name across it.
const Separator = "__"

const (
	// DefaultCallTimeout bounds one tools/call.
	DefaultCallTimeout = 60 * time.Second
	// DefaultRestartDelay is the fixed delay between connects of a failed server.
	DefaultRestartDelay = 2 * time.Second
	// DefaultProbeTimeout is how long a stdio server may leave server/discover unanswered.
	DefaultProbeTimeout = 3 * time.Second
	// MaxInputRounds caps the round trips of one request that keeps asking for input.
	MaxInputRounds = 4
)

// ServerConfig is one configured server. Set Command or URL, not both.
type ServerConfig struct {
	// Label is the prefix of the server's tools: "github" gives "github__search".
	Label string
	// ID keys stored resource snapshots. Empty means Label.
	ID string

	// Command is the argv of a stdio server. Dir and Env are its directory and its whole environment.
	Command []string
	Dir     string
	Env     []string

	// URL is the endpoint of an HTTP server.
	URL        string
	HTTPClient *http.Client
	Headers    map[string]string
	UserAgent  string

	// AllowTools and DenyTools filter the advertised tools by their unprefixed name. A filtered tool is absent.
	AllowTools []string
	DenyTools  []string
	// ReadonlyTools names the tools the host declares read-only. The hint of the server never sets ToolDecl.Readonly.
	ReadonlyTools []string

	// CallTimeout bounds one tools/call. Zero means DefaultCallTimeout.
	CallTimeout time.Duration
}

// Root is one directory the client offers a server.
type Root struct {
	URI  string `json:"uri"`
	Name string `json:"name,omitempty"`
}

// ElicitRequest is a server's request for input from the user.
type ElicitRequest struct {
	// Server is the label of the server that asks.
	Server string
	// Mode is "form" or "url". A request without one is a form.
	Mode    string
	Message string
	// RequestedSchema is the JSON Schema of a form's answer.
	RequestedSchema json.RawMessage
	URL             string
}

// ElicitResult is the user's answer. Action is "accept", "decline" or "cancel".
type ElicitResult struct {
	Action  string          `json:"action"`
	Content json.RawMessage `json:"content,omitempty"`
}

// SamplingRequest is a server's request for a model call.
type SamplingRequest struct {
	Server string
	Params json.RawMessage
}

// ListKind names a list a server reports as changed.
type ListKind string

// The lists a server reports as changed.
const (
	ListTools     ListKind = "tools"
	ListPrompts   ListKind = "prompts"
	ListResources ListKind = "resources"
)

// Config is the servers and the host's callbacks. Every callback runs on a
// goroutine of the client and must not block for long.
type Config struct {
	Servers []ServerConfig

	// ClientName and ClientVersion identify the host to a server.
	ClientName    string
	ClientVersion string

	// A nil callback leaves its capability undeclared. A server must then not ask for it.
	Roots  func(ctx context.Context) ([]Root, error)
	Elicit func(ctx context.Context, req ElicitRequest) (ElicitResult, error)
	Sample func(ctx context.Context, req SamplingRequest) (json.RawMessage, error)

	// OnServerState hears every change of a server's state.
	OnServerState func(ServerState)
	// OnListChanged fires after the client read a changed list again.
	OnListChanged func(label string, what ListKind)
	// OnStderr hears each line a stdio server writes to stderr. It is log text, not an error report.
	OnStderr func(label, line string)

	// RestartDelay is the fixed delay between connects. Zero means DefaultRestartDelay.
	RestartDelay time.Duration
	// ProbeTimeout bounds the server/discover probe on stdio. Zero means DefaultProbeTimeout.
	ProbeTimeout time.Duration
}

// Phase is where a server is in its life.
type Phase string

// The phases of a server.
const (
	PhaseIdle       Phase = "idle"
	PhaseConnecting Phase = "connecting"
	PhaseReady      Phase = "ready"
	PhaseFailed     Phase = "failed"
	PhaseStopped    Phase = "stopped"
)

// ExcludedTool is a tool the server lists and the client does not offer.
type ExcludedTool struct {
	Name   string
	Reason string
}

// ToolInfo is what a server says about one offered tool.
type ToolInfo struct {
	// Name is the advertised name, with the label. Tool is the server's own name.
	Name, Tool   string
	Title        string
	Description  string
	OutputSchema json.RawMessage
	// ClaimsReadonly is the server's readOnlyHint. Readonly is the host's declaration.
	ClaimsReadonly bool
	Readonly       bool
}

// ServerState is one server as of its last change.
type ServerState struct {
	Label string
	Phase Phase
	// Transport is "stdio", "streamable-http" or "http+sse". It is empty before the first connect.
	Transport string
	// Version is the negotiated protocol revision.
	Version string
	// ServerName and ServerVersion are what the server reports. They are display text only.
	ServerName, ServerVersion string
	// Err is why the last connect or connection failed. It stays while the client connects again.
	Err error
	// Attempts counts the connects since the server was last ready.
	Attempts int
	// Since is when the server entered this phase.
	Since    time.Time
	Tools    []ToolInfo
	Excluded []ExcludedTool
	// Warnings are findings that do not stop the server: an unmatched filter, a deprecated transport.
	Warnings []string
	Prompts  int
}
