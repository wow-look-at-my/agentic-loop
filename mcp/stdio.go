// stdio.go holds stdioConn.

package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

const (
	// The line buffer of a stream. A tool result can carry a base64 image.
	scanInitial = 64 << 10
	scanMax     = 8 << 20
	// shutdownStep is how long each step of a stdio shutdown waits.
	shutdownStep = 2 * time.Second
)

// stdioConn is a server the client runs as a subprocess. Each line of its
// stdout is one message.
type stdioConn struct {
	cmd   *exec.Cmd
	stdin io.WriteCloser
	wmu   sync.Mutex

	ids  idSource
	pend *pending
	in   inbound

	exited   chan struct{}
	failure  error
	closeOne sync.Once
}

// startStdio runs the server. stderr hears each line the server logs.
func startStdio(cfg ServerConfig, in inbound, stderr func(line string)) (*stdioConn, error) {
	if len(cfg.Command) == 0 {
		return nil, fmt.Errorf("mcp server %q has no command", cfg.Label)
	}
	cmd := exec.Command(cfg.Command[0], cfg.Command[1:]...)
	cmd.Dir = cfg.Dir
	// A nil Env would inherit the host's environment. The host states it instead.
	cmd.Env = append([]string{}, cfg.Env...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	errPipe, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start %q: %w", cfg.Command, err)
	}
	c := &stdioConn{cmd: cmd, stdin: stdin, pend: newPending(), in: in, exited: make(chan struct{})}
	var logs sync.WaitGroup
	logs.Add(1)
	go func() {
		defer logs.Done()
		sc := bufio.NewScanner(errPipe)
		sc.Buffer(make([]byte, 0, scanInitial), scanMax)
		for sc.Scan() {
			if stderr != nil {
				stderr(sc.Text())
			}
		}
	}()
	go c.read(stdout, &logs)
	return c, nil
}

// read delivers each line of stdout until the server closes it.
func (c *stdioConn) read(stdout io.Reader, logs *sync.WaitGroup) {
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 0, scanInitial), scanMax)
	for sc.Scan() {
		var m message
		if json.Unmarshal(sc.Bytes(), &m) != nil {
			continue
		}
		if m.isResponse() {
			c.pend.deliver(&m)
		} else if c.in != nil {
			c.in(&m)
		}
	}
	readErr := sc.Err()
	logs.Wait()
	waitErr := c.cmd.Wait()
	switch {
	case waitErr != nil:
		c.failure = fmt.Errorf("server exited (%v)", waitErr)
	case readErr != nil:
		c.failure = fmt.Errorf("read server output: %w", readErr)
	default:
		c.failure = fmt.Errorf("server exited (exit status 0)")
	}
	// The cause is readable before any waiting call wakes.
	close(c.exited)
	c.pend.fail()
}

func (c *stdioConn) write(b []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	select {
	case <-c.exited:
		return c.failure
	default:
	}
	if _, err := c.stdin.Write(append(b, '\n')); err != nil {
		return fmt.Errorf("write to server: %w", err)
	}
	return nil
}

func (c *stdioConn) call(ctx context.Context, method string, params any, _ callInfo) (*message, error) {
	id := c.ids.next()
	b, err := encode(id, method, params)
	if err != nil {
		return nil, err
	}
	ch := c.pend.add(id)
	if ch == nil {
		return nil, c.cause()
	}
	if err := c.write(b); err != nil {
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
		// stdio has one shared channel, so a notification is the only way to cancel.
		_ = c.notify(context.Background(), "notifications/cancelled", map[string]any{"requestId": id})
		return nil, ctx.Err()
	}
}

func (c *stdioConn) notify(_ context.Context, method string, params any) error {
	b, err := encode(nil, method, params)
	if err != nil {
		return err
	}
	return c.write(b)
}

func (c *stdioConn) respond(_ context.Context, id json.RawMessage, result any, rpcErr *RPCError) error {
	b, err := encodeResponse(id, result, rpcErr)
	if err != nil {
		return err
	}
	return c.write(b)
}

func (c *stdioConn) done() <-chan struct{} { return c.exited }

func (c *stdioConn) cause() error {
	select {
	case <-c.exited:
		return c.failure
	default:
		return errClosed
	}
}

func (c *stdioConn) name() string { return "stdio" }

// close asks the server to exit: end of input, then SIGTERM, then a kill.
func (c *stdioConn) close() {
	c.closeOne.Do(func() {
		c.wmu.Lock()
		_ = c.stdin.Close()
		c.wmu.Unlock()
		if c.waitExit(shutdownStep) {
			return
		}
		_ = c.cmd.Process.Signal(syscall.SIGTERM)
		if c.waitExit(shutdownStep) {
			return
		}
		_ = c.cmd.Process.Kill()
		<-c.exited
	})
}

func (c *stdioConn) waitExit(d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-c.exited:
		return true
	case <-t.C:
		return false
	}
}
