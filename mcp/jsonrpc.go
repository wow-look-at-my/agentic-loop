// jsonrpc.go holds message.

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"sync/atomic"
)

// message is one JSON-RPC message in any of its forms.
type message struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

func (m *message) isRequest() bool      { return m.Method != "" && len(m.ID) > 0 }
func (m *message) isNotification() bool { return m.Method != "" && len(m.ID) == 0 }
func (m *message) isResponse() bool     { return m.Method == "" && len(m.ID) > 0 }

// RPCError is a JSON-RPC error response from a server.
type RPCError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *RPCError) Error() string {
	return fmt.Sprintf("mcp error %d: %s", e.Code, e.Message)
}

// The error codes only a modern server sends.
const (
	codeHeaderMismatch     = -32020
	codeMissingCapability  = -32021
	codeUnsupportedVersion = -32022
	codeMethodNotFound     = -32601
)

// modern reports whether only a server of the per-request era sends this error.
func (e *RPCError) modern() bool {
	switch e.Code {
	case codeHeaderMismatch, codeMissingCapability, codeUnsupportedVersion:
		return true
	}
	return false
}

// supportedVersions reads the versions an unsupported-version error lists.
func (e *RPCError) supportedVersions() []string {
	var d struct {
		Supported []string `json:"supported"`
	}
	_ = json.Unmarshal(e.Data, &d)
	return d.Supported
}

// errClosed is the failure of a call on a connection that ended.
var errClosed = errors.New("mcp connection closed")

// callInfo is what a transport mirrors into headers.
type callInfo struct {
	// version is the MCP-Protocol-Version header. Empty sends none.
	version string
	// name is params.name or params.uri.
	name string
	// params are the Mcp-Param headers of a tool call.
	params map[string]string
	// modern selects the per-request headers.
	modern bool
	// stream keeps the response stream open for notifications until ctx ends.
	stream bool
}

// conn is one transport to one server.
type conn interface {
	// call sends a request and returns its response. A Go error is a transport failure.
	call(ctx context.Context, method string, params any, info callInfo) (*message, error)
	// notify sends a notification.
	notify(ctx context.Context, method string, params any) error
	// respond answers a request the server sent.
	respond(ctx context.Context, id json.RawMessage, result any, rpcErr *RPCError) error
	// done closes when the connection can carry no more calls. Its failure is cause.
	done() <-chan struct{}
	cause() error
	// close ends the connection and frees what it holds.
	close()
	// name is the transport's name for a host.
	name() string
}

// inbound receives what a server sends unasked: notifications and requests.
type inbound func(m *message)

// idSource gives each request of one connection its own id.
type idSource struct{ n atomic.Int64 }

func (s *idSource) next() json.RawMessage {
	return json.RawMessage(strconv.FormatInt(s.n.Add(1), 10))
}

// pending correlates the responses on a shared stream with their requests.
type pending struct {
	mu      sync.Mutex
	waiters map[string]chan *message
	closed  bool
}

func newPending() *pending { return &pending{waiters: map[string]chan *message{}} }

// add registers a request id. It returns nil after fail.
func (p *pending) add(id json.RawMessage) chan *message {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil
	}
	ch := make(chan *message, 1)
	p.waiters[string(id)] = ch
	return ch
}

func (p *pending) drop(id json.RawMessage) {
	p.mu.Lock()
	delete(p.waiters, string(id))
	p.mu.Unlock()
}

// deliver hands a response to its request. An unknown id is dropped.
func (p *pending) deliver(m *message) {
	p.mu.Lock()
	ch := p.waiters[string(m.ID)]
	delete(p.waiters, string(m.ID))
	p.mu.Unlock()
	if ch != nil {
		ch <- m
	}
}

// fail ends every waiting request.
func (p *pending) fail() {
	p.mu.Lock()
	p.closed = true
	ws := p.waiters
	p.waiters = map[string]chan *message{}
	p.mu.Unlock()
	for _, ch := range ws {
		close(ch)
	}
}

// encode builds one request or notification.
func encode(id json.RawMessage, method string, params any) ([]byte, error) {
	m := message{JSONRPC: "2.0", ID: id, Method: method}
	if params != nil {
		b, err := json.Marshal(params)
		if err != nil {
			return nil, fmt.Errorf("mcp: encode %s params: %w", method, err)
		}
		m.Params = b
	}
	return json.Marshal(m)
}

// encodeResponse builds the answer to a server's request.
func encodeResponse(id json.RawMessage, result any, rpcErr *RPCError) ([]byte, error) {
	m := message{JSONRPC: "2.0", ID: id, Error: rpcErr}
	if rpcErr == nil {
		b, err := json.Marshal(result)
		if err != nil {
			return nil, err
		}
		m.Result = b
	}
	return json.Marshal(m)
}
