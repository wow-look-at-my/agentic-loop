// http.go holds HTTPError.

package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// HTTPError is an HTTP failure whose body is not a JSON-RPC message.
type HTTPError struct {
	Status int
	Body   string
}

func (e *HTTPError) Error() string {
	if e.Body == "" {
		return fmt.Sprintf("http status %d", e.Status)
	}
	return fmt.Sprintf("http status %d: %s", e.Status, e.Body)
}

// notThisTransport reports a status that means the endpoint speaks another transport or era.
func (e *HTTPError) notThisTransport() bool {
	switch e.Status {
	case http.StatusBadRequest, http.StatusNotFound, http.StatusMethodNotAllowed:
		return true
	}
	return false
}

const sessionHeader = "Mcp-Session-Id"

// httpConn is the Streamable HTTP transport: one POST for each message.
type httpConn struct {
	url     string
	client  *http.Client
	headers map[string]string
	agent   string
	in      inbound
	ids     idSource

	// session and version are the session id and the revision of a server of the handshake era.
	version atomic.Pointer[string]
	session atomic.Pointer[string]

	lost     chan struct{}
	lostOnce sync.Once
	failure  error
}

func newHTTPConn(cfg ServerConfig, in inbound) *httpConn {
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{}
	}
	return &httpConn{url: cfg.URL, client: client, headers: cfg.Headers, agent: cfg.UserAgent, in: in, lost: make(chan struct{})}
}

// headerValue encodes a value for a mirrored header.
func headerValue(v string) string {
	plain := v == strings.TrimSpace(v) && !(strings.HasPrefix(v, "=?base64?") && strings.HasSuffix(v, "?="))
	for i := 0; plain && i < len(v); i++ {
		if c := v[i]; c != '\t' && (c < 0x20 || c > 0x7e) {
			plain = false
		}
	}
	if plain {
		return v
	}
	return "=?base64?" + base64.StdEncoding.EncodeToString([]byte(v)) + "?="
}

func (c *httpConn) newRequest(ctx context.Context, method string, body []byte) (*http.Request, error) {
	var r io.Reader
	if body != nil {
		r = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.url, r)
	if err != nil {
		return nil, err
	}
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	if c.agent != "" {
		req.Header.Set("User-Agent", c.agent)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if v := c.version.Load(); v != nil {
		req.Header.Set("MCP-Protocol-Version", *v)
	}
	if id := c.session.Load(); id != nil {
		req.Header.Set(sessionHeader, *id)
	}
	return req, nil
}

func (c *httpConn) post(ctx context.Context, body []byte, rpcMethod string, info callInfo) (*http.Response, error) {
	req, err := c.newRequest(ctx, http.MethodPost, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json, text/event-stream")
	if info.version != "" {
		req.Header.Set("MCP-Protocol-Version", info.version)
	}
	if info.modern {
		req.Header.Set("Mcp-Method", rpcMethod)
		if info.name != "" {
			req.Header.Set("Mcp-Name", headerValue(info.name))
		}
		for k, v := range info.params {
			req.Header.Set("Mcp-Param-"+k, headerValue(v))
		}
	}
	return c.client.Do(req)
}

// failed turns a non-2xx response into a message or an HTTPError.
func (c *httpConn) failed(resp *http.Response) (*message, error) {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if resp.StatusCode == http.StatusNotFound && c.session.Load() != nil {
		// The server forgot the session. Only a new handshake recovers.
		c.lose(fmt.Errorf("server ended the session (http status 404)"))
	}
	var m message
	if json.Unmarshal(b, &m) == nil && m.Error != nil {
		return &m, nil
	}
	return nil, &HTTPError{Status: resp.StatusCode, Body: strings.TrimSpace(string(b))}
}

func (c *httpConn) call(ctx context.Context, method string, params any, info callInfo) (*message, error) {
	id := c.ids.next()
	body, err := encode(id, method, params)
	if err != nil {
		return nil, err
	}
	resp, err := c.post(ctx, body, method, info)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return c.failed(resp)
	}
	if sid := resp.Header.Get(sessionHeader); sid != "" && method == "initialize" {
		c.session.Store(&sid)
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		b, err := io.ReadAll(io.LimitReader(resp.Body, scanMax))
		if err != nil {
			return nil, fmt.Errorf("read response: %w", err)
		}
		var m message
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, fmt.Errorf("response to %s is not a JSON-RPC message: %w", method, err)
		}
		return &m, nil
	}
	var answer *message
	err = readSSE(resp.Body, func(_, data string) bool {
		var m message
		if json.Unmarshal([]byte(data), &m) != nil {
			return true
		}
		if m.isResponse() && string(m.ID) == string(id) {
			answer = &m
			return false
		}
		if c.in != nil {
			c.in(&m)
		}
		return true
	})
	if answer != nil {
		return answer, nil
	}
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err == nil {
		err = io.ErrUnexpectedEOF
	}
	return nil, fmt.Errorf("response stream of %s ended with no response: %w", method, err)
}

func (c *httpConn) send(ctx context.Context, body []byte, method string) error {
	resp, err := c.post(ctx, body, method, callInfo{})
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		if m, err := c.failed(resp); err != nil {
			return err
		} else if m != nil {
			return m.Error
		}
	}
	return nil
}

func (c *httpConn) notify(ctx context.Context, method string, params any) error {
	b, err := encode(nil, method, params)
	if err != nil {
		return err
	}
	return c.send(ctx, b, method)
}

func (c *httpConn) respond(ctx context.Context, id json.RawMessage, result any, rpcErr *RPCError) error {
	b, err := encodeResponse(id, result, rpcErr)
	if err != nil {
		return err
	}
	return c.send(ctx, b, "")
}

// listen reads the standalone stream of a server of the handshake era. It
// returns false when the server offers no such stream.
func (c *httpConn) listen(ctx context.Context) bool {
	req, err := c.newRequest(ctx, http.MethodGet, nil)
	if err != nil {
		return false
	}
	req.Header.Set("Accept", "text/event-stream")
	resp, err := c.client.Do(req)
	if err != nil {
		return true
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return false
	}
	_ = readSSE(resp.Body, func(_, data string) bool {
		var m message
		if json.Unmarshal([]byte(data), &m) == nil && !m.isResponse() && c.in != nil {
			c.in(&m)
		}
		return true
	})
	return true
}

func (c *httpConn) lose(err error) {
	c.lostOnce.Do(func() {
		c.failure = err
		close(c.lost)
	})
}

func (c *httpConn) done() <-chan struct{} { return c.lost }

func (c *httpConn) cause() error {
	select {
	case <-c.lost:
		return c.failure
	default:
		return errClosed
	}
}

func (c *httpConn) name() string { return "streamable-http" }

// close ends a session of the handshake era. A modern server holds nothing to end.
func (c *httpConn) close() {
	if c.session.Load() == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), shutdownStep)
	defer cancel()
	if req, err := c.newRequest(ctx, http.MethodDelete, nil); err == nil {
		if resp, err := c.client.Do(req); err == nil {
			resp.Body.Close()
		}
	}
}

// readSSE calls on for each event of a stream until on returns false.
func readSSE(r io.Reader, on func(event, data string) bool) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, scanInitial), scanMax)
	var event string
	var data []string
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			if len(data) > 0 {
				if !on(event, strings.Join(data, "\n")) {
					return nil
				}
			}
			event, data = "", nil
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		field, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch field {
		case "event":
			event = value
		case "data":
			data = append(data, value)
		}
	}
	if len(data) > 0 {
		on(event, strings.Join(data, "\n"))
	}
	return sc.Err()
}

// sseConn is the deprecated HTTP+SSE transport: one GET stream carries every
// response, and each message is a POST to the endpoint the stream names.
type sseConn struct {
	*httpConn
	pend   *pending
	post   string
	cancel context.CancelFunc
}

// dialSSE opens the stream and waits for the endpoint event.
func dialSSE(ctx context.Context, cfg ServerConfig, in inbound) (*sseConn, error) {
	sctx, cancel := context.WithCancel(context.Background())
	c := &sseConn{httpConn: newHTTPConn(cfg, in), pend: newPending(), cancel: cancel}
	req, err := c.newRequest(sctx, http.MethodGet, nil)
	if err != nil {
		cancel()
		return nil, err
	}
	req.Header.Set("Accept", "text/event-stream")
	stop := context.AfterFunc(ctx, cancel)
	resp, err := c.client.Do(req)
	if err != nil {
		stop()
		cancel()
		return nil, err
	}
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		stop()
		_, herr := c.failed(resp)
		resp.Body.Close()
		cancel()
		if herr == nil {
			herr = &HTTPError{Status: resp.StatusCode}
		}
		return nil, herr
	}
	endpoint := make(chan string, 1)
	go func() {
		defer resp.Body.Close()
		err := readSSE(resp.Body, func(event, data string) bool {
			if event == "endpoint" {
				select {
				case endpoint <- data:
				default:
				}
				return true
			}
			var m message
			if json.Unmarshal([]byte(data), &m) != nil {
				return true
			}
			if m.isResponse() {
				c.pend.deliver(&m)
			} else if c.in != nil {
				c.in(&m)
			}
			return true
		})
		if err == nil {
			err = io.EOF
		}
		c.lose(fmt.Errorf("event stream dropped (%v)", err))
		c.pend.fail()
	}()
	select {
	case ep := <-endpoint:
		stop()
		base, err := url.Parse(cfg.URL)
		if err != nil {
			cancel()
			return nil, err
		}
		ref, err := url.Parse(ep)
		if err != nil {
			cancel()
			return nil, fmt.Errorf("endpoint event names a bad URL %q: %w", ep, err)
		}
		c.post = base.ResolveReference(ref).String()
		return c, nil
	case <-c.lost:
		stop()
		cancel()
		return nil, c.failure
	case <-time.After(30 * time.Second):
		stop()
		cancel()
		return nil, fmt.Errorf("the event stream sent no endpoint event")
	}
}

func (c *sseConn) write(ctx context.Context, body []byte) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.post, bytes.NewReader(body))
	if err != nil {
		return err
	}
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	if c.agent != "" {
		req.Header.Set("User-Agent", c.agent)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		return &HTTPError{Status: resp.StatusCode, Body: strings.TrimSpace(string(b))}
	}
	return nil
}

func (c *sseConn) call(ctx context.Context, method string, params any, _ callInfo) (*message, error) {
	id := c.ids.next()
	b, err := encode(id, method, params)
	if err != nil {
		return nil, err
	}
	ch := c.pend.add(id)
	if ch == nil {
		return nil, c.cause()
	}
	if err := c.write(ctx, b); err != nil {
		c.pend.drop(id)
		return nil, err
	}
	select {
	case m, ok := <-ch:
		if !ok {
			return nil, c.cause()
		}
		return m, nil
	case <-ctx.Done():
		c.pend.drop(id)
		_ = c.notify(context.Background(), "notifications/cancelled", map[string]any{"requestId": id})
		return nil, ctx.Err()
	}
}

func (c *sseConn) notify(ctx context.Context, method string, params any) error {
	b, err := encode(nil, method, params)
	if err != nil {
		return err
	}
	return c.write(ctx, b)
}

func (c *sseConn) respond(ctx context.Context, id json.RawMessage, result any, rpcErr *RPCError) error {
	b, err := encodeResponse(id, result, rpcErr)
	if err != nil {
		return err
	}
	return c.write(ctx, b)
}

func (c *sseConn) name() string { return "http+sse" }

func (c *sseConn) close() { c.cancel() }
