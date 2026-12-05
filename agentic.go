// Package agentic is the module-root package. The agentic tool loop,
// re-exported from the implementation in internal/loop so the module
// root stays small forwarding file.
//
// Everything the loop package exposes — the Run loop, tools, approval,
// the wire half (aliases of the client types), compaction, sub-agent and
// resource-watch machinery. Everything the loop package is available
// here by the same names, and the optional tool families (vfs, repo,
// subagent, webfetch, todo, resources) import this package. The
// implementation lives in internal/loop; this file only forwards it.
package agentic

import (
	"context"
	"encoding/json"

	loop "github.com/wow-look-at-my/agentic-loop/internal/loop"
)

type APIError = loop.APIError
type AnthropicConfig = loop.AnthropicConfig
type Approval = loop.Approval
type Approver = loop.Approver
type AssistantMessageEvent = loop.AssistantMessageEvent
type CompactResult = loop.CompactResult
type Completion = loop.Completion
type CompactionEvent = loop.CompactionEvent
type CompactionFailedEvent = loop.CompactionFailedEvent
type Config = loop.Config
type ContextWindowEvent = loop.ContextWindowEvent
type Dialect = loop.Dialect
type ElapsedTime = loop.ElapsedTime
type Events = loop.Events
type FinalizeAssistantEvent = loop.FinalizeAssistantEvent
type Gate = loop.Gate
type Inbox = loop.Inbox
type Message = loop.Message
type MessageID = loop.MessageID
type MessageQueue = loop.MessageQueue
type Limits = loop.Limits
type ModelLimiter = loop.ModelLimiter
type ModelList = loop.ModelList
type OpenAIConfig = loop.OpenAIConfig
type OutputDeduper = loop.OutputDeduper
type PromptProgress = loop.PromptProgress
type Provider = loop.Provider
type ProviderConfig = loop.ProviderConfig
type QueuedMessage = loop.QueuedMessage
type RateLimiter = loop.RateLimiter
type Rates = loop.Rates
type Request = loop.Request
type ResourceChange = loop.ResourceChange
type ResourceNoticeEvent = loop.ResourceNoticeEvent
type ResourcePoll = loop.ResourcePoll
type ResourceWatcher = loop.ResourceWatcher
type ResponsesConfig = loop.ResponsesConfig
type CompletionsConfig = loop.CompletionsConfig
type Result = loop.Result
type RetryAttempt = loop.RetryAttempt
type RetryPolicy = loop.RetryPolicy
type Role = loop.Role
type ReplayProbe = loop.ReplayProbe
type StateLossEvent = loop.StateLossEvent
type StopEvent = loop.StopEvent
type StreamEvents = loop.StreamEvents
type SubagentReport = loop.SubagentReport
type SubagentRuns = loop.SubagentRuns
type SubagentState = loop.SubagentState
type SubagentUpdate = loop.SubagentUpdate
type SystemMessage = loop.SystemMessage
type SystemMessageEvent = loop.SystemMessageEvent
type ThinkingBlock = loop.ThinkingBlock
type Timings = loop.Timings
type Tool = loop.Tool
type ArgWatcher = loop.ArgWatcher
type ArgHook = loop.ArgHook
type ToolCall = loop.ToolCall
type ToolCallEvent = loop.ToolCallEvent

// ToolBatchEvent is the param to Events.OnToolBatch.
type ToolBatchEvent = loop.ToolBatchEvent
type ToolContentPart = loop.ToolContentPart
type ToolDecl = loop.ToolDecl
type ToolMessageEvent = loop.ToolMessageEvent
type ToolResult = loop.ToolResult
type ToolResultEvent = loop.ToolResultEvent
type Tools = loop.Tools
type TurnBeginEvent = loop.TurnBeginEvent
type TurnEndEvent = loop.TurnEndEvent
type Usage = loop.Usage
type UserMessage = loop.UserMessage

const RoleSystem = loop.RoleSystem
const RoleUser = loop.RoleUser
const RoleAssistant = loop.RoleAssistant
const RoleTool = loop.RoleTool
const StopEndTurn = loop.StopEndTurn
const StopToolUse = loop.StopToolUse
const StopMaxTokens = loop.StopMaxTokens
const DialectAuto = loop.DialectAuto
const DialectOpenAI = loop.DialectOpenAI
const DialectAnthropic = loop.DialectAnthropic
const DialectResponses = loop.DialectResponses
const DialectCompletions = loop.DialectCompletions

var IsTransient = loop.IsTransient
var IsContextOverflow = loop.IsContextOverflow

// Run answers req in a fresh session, one turn: the one-shot entry point.
var Run = loop.Run

// DialectRefused: see docs/dialect-refusal.md
var DialectRefused = loop.DialectRefused

const ResourceAdded = loop.ResourceAdded
const ResourceModified = loop.ResourceModified
const ResourceRemoved = loop.ResourceRemoved
const StuckNudgeAt = loop.StuckNudgeAt
const StuckFailAt = loop.StuckFailAt
const SubagentQueued = loop.SubagentQueued
const SubagentRunning = loop.SubagentRunning
const SubagentDone = loop.SubagentDone
const SubagentFailed = loop.SubagentFailed
const SubagentAbandoned = loop.SubagentAbandoned
const CompactRequestText = loop.CompactRequestText
const CompactionHandoffPrefix = loop.CompactionHandoffPrefix
const CompactionKind = loop.CompactionKind
const DefaultAutoCompact = loop.DefaultAutoCompact
const DeniedMessage = loop.DeniedMessage
const ElapsedKind = loop.ElapsedKind
const SubagentDeliveryHeader = loop.SubagentDeliveryHeader
const SubagentReportKind = loop.SubagentReportKind
const UnchangedPrefix = loop.UnchangedPrefix
const Version = loop.Version

var DefaultRetry = loop.DefaultRetry
var ErrStuck = loop.ErrStuck
var ErrStateLost = loop.ErrStateLost
var ErrContextWindowConfig = loop.ErrContextWindowConfig
var ErrContextWindowExceeded = loop.ErrContextWindowExceeded

var Anomalous = loop.Anomalous
var Compact = loop.Compact
var CountLineChanges = loop.CountLineChanges
var CountLines = loop.CountLines

// Bool addresses a boolean, for ToolDecl's tri-state behaviour fields:
var Bool = loop.Bool
var DecodeModelList = loop.DecodeModelList
var Dialects = loop.Dialects
var FetchModelList = loop.FetchModelList
var FetchModelListPages = loop.FetchModelListPages
var ModelLimitsOf = loop.ModelLimitsOf
var ForwardModelLimits = loop.ForwardModelLimits
var ErrNoModelList = loop.ErrNoModelList
var ErrReasoningRefused = loop.ErrReasoningRefused
var ProbeReasoningReplay = loop.ProbeReasoningReplay
var FormatElapsed = loop.FormatElapsed
var FormatElapsedNotice = loop.FormatElapsedNotice
var FormatResourceNotice = loop.FormatResourceNotice
var FormatSubagentDelivery = loop.FormatSubagentDelivery
var HumanSize = loop.HumanSize
var NewAnthropicProvider = loop.NewAnthropicProvider
var NewGate = loop.NewGate
var NewOpenAIProvider = loop.NewOpenAIProvider
var NewOutputDeduper = loop.NewOutputDeduper
var NewParamStripper = loop.NewParamStripper
var NewRateLimiter = loop.NewRateLimiter
var NewResponsesProvider = loop.NewResponsesProvider
var NewCompletionsProvider = loop.NewCompletionsProvider
var NewSubagentRuns = loop.NewSubagentRuns
var NewTool = loop.NewTool
var WithArgHooks = loop.WithArgHooks
var OneShot = loop.OneShot
var Plural = loop.Plural
var ReadCapped = loop.ReadCapped
var ToolCallID = loop.ToolCallID
var TruncateRunes = loop.TruncateRunes
var UnifiedDiff = loop.UnifiedDiff
var WithToolCallID = loop.WithToolCallID

// EnumSchema is forwarded from internal/loop. A generic function cannot
func EnumSchema[In any](enums map[string][]string) json.RawMessage { return loop.EnumSchema[In](enums) }

// GenerateSchema is forwarded from internal/loop. A generic function cannot
func GenerateSchema[In any]() json.RawMessage { return loop.GenerateSchema[In]() }

// InferSchema is the name of GenerateSchema.
func InferSchema[In any]() json.RawMessage { return loop.GenerateSchema[In]() }

// OnArg is forwarded from internal/loop. A generic function cannot be a var alias.
func OnArg[T any](key string, fn func(ctx context.Context, v T) *ToolResult) ArgHook {
	return loop.OnArg[T](key, fn)
}
