# The MCP client (package `mcp`)

`mcp` connects a host to servers of the Model Context Protocol. A server's tools become ordinary `agentic.Tool` values. Its resources become a `resources.ResourceSource`. Its prompts are a typed API, because a prompt is the user's to run and not the model's.

```go
m, err := mcp.New(mcp.Config{
	Servers: []mcp.ServerConfig{
		{Label: "github", Command: []string{"github-mcp"}, Env: os.Environ()},
		{Label: "docs", URL: "https://example.com/mcp", Headers: map[string]string{"Authorization": "Bearer ..."}},
	},
	OnServerState: func(st mcp.ServerState) { /* draw it */ },
})
m.Connect()                          // returns at once
tools := append(builtins, m.Tools()...) // read at the start of each run
defer m.Close(ctx)
```

## What the host owns

- **The label.** A tool is advertised as `label__tool`. The label is the host's name for the server. The name a server reports is display text and is never used to tell servers apart.
- **The environment and the credentials.** `Env` is the whole environment of a stdio server, and an empty one is an empty environment. An HTTP server takes static `Headers` or an authorizing `HTTPClient`. The library reads no environment and knows no token flow.
- **Which tools are read-only.** `ReadonlyTools` sets `ToolDecl.Readonly`. A server's own `readOnlyHint` never does. It is reported as `ToolInfo.ClaimsReadonly`, and every other tool is `Unvouched`.
- **When a run waits.** `Tools()` returns the tools of the servers that are ready at that moment. `Settled` waits for the first outcome of every server.

## Protocol revisions

The client speaks every published revision and lets each server choose.

| Revision | Shape |
| --- | --- |
| `2026-07-28` | No handshake. Each request carries its version in `_meta`. |

Detection is the specification's own probe. On stdio the client sends `server/discover` first. A `DiscoverResult` or a recognized modern error means the modern shape. Any other error, or no answer inside `ProbeTimeout`, means the handshake. The probe stays open beside the handshake, so a slow modern server is still read as modern.

On HTTP the client posts `server/discover`. If the handshake gets one of those statuses too, the client opens the deprecated HTTP+SSE transport and reports a warning on the server's state.

## Transports

- **stdio.** One JSON-RPC message for each line. stderr goes to `OnStderr` as log text. Shutdown is end of input, then `SIGTERM`, then a kill.
- **Streamable HTTP.** One POST for each message. The modern shape mirrors the method, the name and each `x-mcp-header` parameter into headers. A tool with a bad `x-mcp-header` annotation is excluded. The handshake shape keeps the session id and reads the standalone GET stream.
- **HTTP+SSE.** One GET stream carries every response. A dropped stream fails every call in flight.

## What a tool call returns

| Server answer | `Execute` returns |
| --- | --- |
| Text blocks | `Content`, joined with newlines |
| `structuredContent` | `Structured`, and `Content` when there is no text |
| Image, audio and resource blocks | `Parts`, which never reach the model |
| `isError` | `IsError`, content unchanged |
| A JSON-RPC error | `IsError`, with the code and the message |
| A timeout, a dead process, a dropped stream | a Go error |

A transport failure says `The call may or may not have taken effect.` The client does not know how far the server got. It never sends a call again by itself.

A modern server asks for input with an `input_required` result. A nil callback leaves that capability undeclared.

## Lifecycle

Each server has its own goroutine. A failed connect or a lost connection is tried again every `RestartDelay`, with no cap and no growing delay. `ServerState.Attempts` counts the tries, and `Stop` ends them. A changed tool or prompt list is read again and `OnListChanged` fires. A run in flight keeps the tools it started with.

## Not built

- OAuth discovery and dynamic client registration. Hand the client an authorizing `http.Client`.
- `resources/templates/list` and the Tasks extension.
- Output-schema validation of `structuredContent`.
- `ToolDecl.Title` and `ToolDecl.OutputSchema`. Both are on `ToolInfo` instead.
