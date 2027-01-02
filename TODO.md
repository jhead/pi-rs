# Upstream comparison and port status

The original TypeScript SDK sources match `d3ab2af96` (0.84.2-era main).
The December 4, 2026 review covers the next 5,248 upstream commits through
`41ceb4da7` (1.8.0-era main). [Upstream comparison](https://github.com/earendil-works/pi/compare/d3ab2af969d64997338253c9151190aa1bc33580...41ceb4da736e18d7df8b5c0eef7479a23b2cd629)

The following review covers the next 246 commits through
`00ba0b04dd87c8b7b7db5b7c0434d327ff8f9c88`. The only change in `packages/ai`
updates a live OpenRouter context-overflow test to use
`mistralai/mistral-large-2512`. The Rust catalog already includes that model,
and the existing offline tests cover OpenRouter and Mistral overflow responses.
The rest of the range covers Chord, applications, and preview release tooling.
[Upstream comparison](https://github.com/earendil-works/pi/compare/41ceb4da736e18d7df8b5c0eef7479a23b2cd629...00ba0b04dd87c8b7b7db5b7c0434d327ff8f9c88)

The following review covers the next 893 commits through
`7cf495dd7a90b837afe3ca5eaf35180f561e4b8f`, including Pi 1.9.0 and 1.9.1.
The catalog was refreshed to the verified 1.9.1 revision, and faux models
expose optional `rank` and `label` metadata. Upstream reverted its
cross-provider temperature compatibility change in `699e93dfe`.
[Upstream comparison](https://github.com/earendil-works/pi/compare/00ba0b04dd87c8b7b7db5b7c0434d327ff8f9c88...7cf495dd7a90b837afe3ca5eaf35180f561e4b8f)

The following review covers the next 252 commits through
`8d3d0b452c1f4fabe4bdd277df1a5dc616523fc2`, including Pi 1.10.0. Anthropic
OAuth clients can preserve application tool names. The Qwen Token Plan
adapter supports `thinking_budget` for toggle-only models, and known
models with effort levels can turn thinking off. Windows file mutations
share a queue across casing and canonical path spellings.
[Upstream comparison](https://github.com/earendil-works/pi/compare/7cf495dd7a90b837afe3ca5eaf35180f561e4b8f...8d3d0b452c1f4fabe4bdd277df1a5dc616523fc2)

The following review covers the next 180 commits through
`a514508d17d74a8327222a3815ef8defe5085d81`. File tools now preserve leading
`@` characters in paths such as `@types/global.d.ts`. Upstream's AI test
fixtures follow its live provider listings, while the catalog pin still
selects the verified 1.10.0 dataset. Durable code-mode parking depends on
its persistent task runtime and remains outside the Rust SDK's scope.
[Upstream comparison](https://github.com/earendil-works/pi/compare/8d3d0b452c1f4fabe4bdd277df1a5dc616523fc2...a514508d17d74a8327222a3815ef8defe5085d81)

The following review covers the next 528 commits through
`e5f16d57a36b477ccdb2b3b7f835a511d65628ec`. File tools preserve literal
Unicode spaces on writes and try the written path before lookup variants.
Radius OAuth records the issuing gateway, checks that binding on refresh and
request authentication, and accepts browser paste-back or a loopback callback.
The catalog pin remains on the verified 1.10.0 revision.
[Upstream comparison](https://github.com/earendil-works/pi/compare/a514508d17d74a8327222a3815ef8defe5085d81...e5f16d57a36b477ccdb2b3b7f835a511d65628ec)

The following review covers the next 621 commits through
`e7806c3c6190719e131b5060b9ee33f5747090c5`. Catalog metadata reads the embedded
manifest without decoding the provider shards, preserving the existing public
timestamp and schema APIs. The catalog pin remains on the verified 1.10.0
revision. Durable transcript gap handling and the P4 worker's prompt-cache
warming depend on the upstream runtime and remain outside the Rust SDK.
[Upstream comparison](https://github.com/earendil-works/pi/compare/e5f16d57a36b477ccdb2b3b7f835a511d65628ec...e7806c3c6190719e131b5060b9ee33f5747090c5)

The following review covers the next 380 commits through
`b9adba2e4aeb7242909844eb55bafb6abeb16c88`. Hosts can customize the error
for unavailable tools through the existing tool policy. The standalone
OpenRouter helper filters a caller's chat catalog and applies account limits
and pricing. Provider catalog corrections and Clef 2 await a catalog revision
and, for Clef 2, a decision adapter. Shared client-identity configuration is
deferred because adapters have separate provider-specific User-Agent policies.
P4's per-account refresh, Durable run observers and abort receipts, and the
remote environment and MCP changes depend on runtime APIs outside the SDK.
[Upstream comparison](https://github.com/earendil-works/pi/compare/e7806c3c6190719e131b5060b9ee33f5747090c5...b9adba2e4aeb7242909844eb55bafb6abeb16c88)

The following review covers the next 676 commits through
`aee8aa8c35e6c7c2d826a575e379ec5bb393ccd8`. The shared OAuth landing
page follows the system's light or dark appearance. Rust hosts can render
custom escaped text and use the exact stylesheet for their CSP. The ChatGPT
callback now uses the upstream success message. Existing Rust header merging
already implements case-insensitive overrides. The upstream catalog protocol
change captures a client token in the service's User-Agent parser. The
catalog pin remains at 1.10.0. P4 provider configuration, Windows terminal
hosting, and the coding agent's external editor remain app-level features.
[Upstream comparison](https://github.com/earendil-works/pi/compare/b9adba2e4aeb7242909844eb55bafb6abeb16c88...aee8aa8c35e6c7c2d826a575e379ec5bb393ccd8)

The following review covers the next 315 commits through
`636f5fa032044881cfe10d0f58c30af9aad2db5c`. Image reads name the resolved
file. Hosts can configure line and byte limits for read and bash output,
including shell spill files and read continuation notices. Rust already
counts UTF-8 bytes with string lengths. Durable nested-call subjects,
code-mode output budgets, and PowerShell settings apply to tools beyond
the SDK's current coverage. The MCP image-resource label was reverted
upstream.
[Upstream comparison](https://github.com/earendil-works/pi/compare/aee8aa8c35e6c7c2d826a575e379ec5bb393ccd8...636f5fa032044881cfe10d0f58c30af9aad2db5c)

The following review covers the next 170 commits through
`b807b284b354aaff3b7a8b618d44007cc74d7a50`. Google Generative AI and
Vertex honor explicit `thinkingConfig` and `requiresToolCallId` flags,
with model ID fallbacks for existing models. Radius browser and device
authorization accept an optional host product name. Gemini rolling alias
metadata awaits a verified catalog revision. The Gemini Helium catalog
entry also requires the Google AI Ultra adapter. Radius billing notices
are part of the coding agent UI. Code mode and MCP changes apply to their upstream runtimes.
[Upstream comparison](https://github.com/earendil-works/pi/compare/636f5fa032044881cfe10d0f58c30af9aad2db5c...b807b284b354aaff3b7a8b618d44007cc74d7a50)

The following review covers the next 189 commits through
`51c98db77b1f2376248cbe1a8bdb90be592b6ac3`. The model registry exposes
an in-memory provider recommendation for a model in its current catalog.
Hosts check account eligibility and select their own fallback. Upstream
scoped availability refresh, compaction notices, and thinking level
descriptions belong to the coding agent runtime and UI.
[Upstream comparison](https://github.com/earendil-works/pi/compare/b807b284b354aaff3b7a8b618d44007cc74d7a50...51c98db77b1f2376248cbe1a8bdb90be592b6ac3)

The following review covers the next 134 commits through
`1fdd6b30f28f8a10faf44585750d6af40b6e3f3d`. Hosts can fetch Radius chat
models and the account recommendation from the authenticated gateway and
install both in the registry together. Recommendations remain in memory.
Hosts own credential binding, refresh timing, and clearing recommendations
before a refresh or offline restore. The coding agent's startup model
discovery, fallback policy, and CLI changes remain in the application.
[Upstream comparison](https://github.com/earendil-works/pi/compare/51c98db77b1f2376248cbe1a8bdb90be592b6ac3...1fdd6b30f28f8a10faf44585750d6af40b6e3f3d)

The following review covers the next 101 commits through
`5f7ccdf287f12a752c297442c12deca330499c37`, including Pi 1.11.0. The
verified source release supplies the new catalog, including Claude Opus
and Sonnet 5.6, GPT-6.3 Astra, and Gemini Helium for Google Generative AI.
Anthropic retries rejected preferred strict tools without strict mode and
reports schema enforcement failures as retryable. The Bedrock adapter and
Google AI Ultra remain deferred. Upstream restricted app-specific
User-Agent tokens to first-party services. Shared client identity and the
Pi Roam packaging changes stay outside this port.
[Upstream comparison](https://github.com/earendil-works/pi/compare/1fdd6b30f28f8a10faf44585750d6af40b6e3f3d...5f7ccdf287f12a752c297442c12deca330499c37)

The following review covers the next 43 commits through
`24110871cb139a4a4cfb77fcec32cc6ceb147708`. Radius device authorization emits the
optional `verificationUriComplete` for valid HTTP or HTTPS addresses.
Hosts can sort provider lists by upstream preference without loading the
catalog. Local shell timeouts count from spawn. Shell exit diagnostics for
background pipe holders remain deferred because the Rust shell uses a
bounded post-exit drain. Google AI Ultra and Bedrock remain deferred. The
Pi Roam provider picker, Chord plugins, remote environment launcher, and
coding agent's Radius MCP prompt belong to their respective applications.
[Upstream comparison](https://github.com/earendil-works/pi/compare/5f7ccdf287f12a752c297442c12deca330499c37...24110871cb139a4a4cfb77fcec32cc6ceb147708)

The following review covers the next 453 commits through
`a6f957f279b5ae6285b0e72070719d962ba17c20`. Providers size standalone
compaction summaries using the model and available context, including
summaries of split turns. The reserve still determines when automatic
compaction starts. A summary that hits the provider's token limit fails
without yielding a checkpoint. The model catalog pin is unchanged.
Upstream reverted the MCP OAuth client changes during this range. The
Chord install changes, macOS environment daemon fixes, and Pi Roam
application and test changes apply outside the Rust SDK.
[Upstream comparison](https://github.com/earendil-works/pi/compare/24110871cb139a4a4cfb77fcec32cc6ceb147708...a6f957f279b5ae6285b0e72070719d962ba17c20)

The following review covers the next 45 commits through
`cd9c7cd4bcb93a318d99a7d6e2ccc9cea3aac6c7`. SQLite session search
finds one- and two-character Chinese, Japanese, and Korean terms as
literal substrings in canonical entries. The existing trigram index
handles longer terms and needs no migration. Pi Roam's device-code UI
uses the optional verification link the SDK already emits. Its subagent
allowlist applies to the application harness. Staged remote writes depend
on the unported environment daemon protocol. The provider code changes
were comments about bundling, and the model catalog pin is unchanged.
[Upstream comparison](https://github.com/earendil-works/pi/compare/a6f957f279b5ae6285b0e72070719d962ba17c20...cd9c7cd4bcb93a318d99a7d6e2ccc9cea3aac6c7)

The following review covers the next 76 commits through
`99807607b652a36197568751315ed14405b5c9d4`, including Pi 1.12.0.
The verified release catalog adds Kimi K3.2 Flash, GLM-5.4, and Claude 5.6
on more providers. Larger programmatic shell results depend on Durable's
nested-tool caller and structured-output APIs. Rust standalone calls expose
the complete output through the spill path and retain their current result
shape. The Node dependency patches, live Chord principal updates, and
Pi Roam transcript and tool-set rules apply to their upstream components.
[Upstream comparison](https://github.com/earendil-works/pi/compare/cd9c7cd4bcb93a318d99a7d6e2ccc9cea3aac6c7...99807607b652a36197568751315ed14405b5c9d4)

The following review covers the next six commits through
`295ba95efc37a1096fe9aea1f6ee518447968008`. All six apply to Pi Roam's
plugin reload workflow, tab behavior, widget downloads, and notifications
for workspace archival, restoration, and removal. The SDK packages and
model catalog pin are unchanged in this range.
[Upstream comparison](https://github.com/earendil-works/pi/compare/99807607b652a36197568751315ed14405b5c9d4...295ba95efc37a1096fe9aea1f6ee518447968008)

The following review covers the next four commits through
`d5c6ac060b2949b62a0ff274da7e27fb10ed0cbb`. Rust local writes
already check cancellation before submitting the write and finish once
submitted. The port adds upstream regression coverage for an existing
file when cancellation arrives before or during a write. Windows socket
shutdown and listing tests apply to the upstream environment daemon.
Shell exit-time diagnostics remain deferred. The model catalog pin is
unchanged.
[Upstream comparison](https://github.com/earendil-works/pi/compare/295ba95efc37a1096fe9aea1f6ee518447968008...d5c6ac060b2949b62a0ff274da7e27fb10ed0cbb)

The following review covers the next four commits through
`6549fef836a13f6e9e8a073761c809616e5dd19a`. The Copilot Grok 4.7
routing test now covers the Responses API in the pinned Rust catalog.
The model catalog pin is unchanged. Radius relay reconnect and enrollment
changes belong to the upstream environment daemon and Pi Roam. Widget
file-picker guidance applies to Pi Roam's browser UI.
[Upstream comparison](https://github.com/earendil-works/pi/compare/d5c6ac060b2949b62a0ff274da7e27fb10ed0cbb...6549fef836a13f6e9e8a073761c809616e5dd19a)

The following review covers the next commit through
`58ac65df2476a35430267a9d0c77fb9f9cb9a5a4`. Normal-priority LaunchAgent and scheduled
task settings apply to the upstream `pi-env` service installer. Rust's
local shell launches commands from its host process. The catalog pin is
unchanged.
[Upstream comparison](https://github.com/earendil-works/pi/compare/6549fef836a13f6e9e8a073761c809616e5dd19a...58ac65df2476a35430267a9d0c77fb9f9cb9a5a4)

The following review covers the next five commits through
`0bf1039d2114805fbbc88d9f5493b70205f55398`. Offline xAI Responses tests
cover Grok 5 Beta's reasoning levels, output budget, image input, tool
replay, and pricing thresholds. Moonshot China Kimi K2.7 Code tests
cover the HighSpeed variant and omission of unsupported thinking-off
fields. The catalog pin remains on Pi 1.12.0.
The built-in Grok 5 Beta entry and global Moonshot
delistings await a published catalog revision. The Moonshot default
change belongs to the coding agent. Workspace removal and plugin
dependency installation belong to Pi Roam.
[Upstream comparison](https://github.com/earendil-works/pi/compare/58ac65df2476a35430267a9d0c77fb9f9cb9a5a4...0bf1039d2114805fbbc88d9f5493b70205f55398)

The latest review covers the next 45 commits through
`fb582c9f461a7b5711aff99d59de29aff4d0be96`. Pi Roam's interface,
installation, and remote execution context changes apply to the app.
Chord's HTTP route mirroring and plugin API versioning apply to its
Node host. The remaining changes cover upstream release tooling.
The SDK needs no port for this range. The Pi 1.12.0 catalog pin is
unchanged, so the Grok 5 Beta entry and global Moonshot delistings
still await a published catalog revision.
[Upstream comparison](https://github.com/earendil-works/pi/compare/0bf1039d2114805fbbc88d9f5493b70205f55398...fb582c9f461a7b5711aff99d59de29aff4d0be96)

The SDK uses the host's existing manual OAuth prompt interface. Dedicated
redirect catchers, Radius-specific catalog storage, and the coding agent's
multi-path mutation queue are deferred. Durable nested-call subjects depend on
its persistent task runtime.

Google AI Ultra still needs a Google Interactions adapter and OAuth client
configuration supplied by the host. Pi's llama.cpp model discovery and the
coding agent's system prompt formatting remain in the application layer.
Durable's positional prompt entries and MCP transport changes apply to
components outside the Rust SDK's current coverage.

## Changes in the standalone SDK

| Area | Updates |
| --- | --- |
| Agent and tools | Request preparation, turn completion hooks, queue previews, consistent results for aborted tool batches, tool timing, a standalone tool invocation API, and single-object edit arguments |
| Models and credentials | 1,762 chat models from the verified schema-6 catalog, current thinking and input limits, rotated OAuth token persistence, account-directed Copilot enrollment, direct ChatGPT sign-in, Meta device sign-in, and credential resolution on each SDK request |
| Provider streaming | Streamed tool calls retain parse errors, SSE preserves arbitrary chunk boundaries, Anthropic and OpenAI HTTP hooks see rejected requests, OpenRouter billed totals are preserved, and model adapters honor current reasoning, caching and tool capabilities |
| Storage | JSONL discovery reads headers, new sessions become visible atomically, and SQLite discovery skips unreadable metadata while opening a specific session reports errors |
| Telemetry | Trace context propagation and links, counters and histograms, queries over the in-memory trace and metric store, and chronological trace rendering |

See the [crate overview](README.md#crates) for the public entry points. The
[model catalog](crates/pi-catalog/README.md) records the data revision and
refresh procedure. Provider compatibility tests use local HTTP fixtures.

## Session compatibility

The Rust SDK retains format-4 JSONL, the original SQLite session schema and
version-1 CBOR framing. Its fixtures cover JSONL bytes, SQLite migrations and
CBOR captured from the baseline TypeScript encoder. These are the compatibility
targets for existing SDK hosts.

Upstream implemented durable execution and subsequently replaced the
experimental harness and socket packages. Adopting those APIs would require a
new persistence and peer protocol. See the [harness removal](https://github.com/earendil-works/pi/commit/7fd478a2e888ebc28869566f33a186303d372838)
and [experimental server removal](https://github.com/earendil-works/pi/commit/7472cda0d).

## Coverage boundaries

Applications provide their own interface. The CLI, TUI, slash commands, extension
host, eval runner and release tooling remain outside the Rust SDK.

Pi 1.x also introduced Chord services, the `pi-durable` engine, MCP and code-mode
packages, classifier models, and transcript-level changes to system messages
and tool definitions. The port still uses the original context with a system prompt
and tools per request. Newer Anthropic message threads and workload-identity
federation remain unported. Hosts manage account catalog selection and
persistence. The OpenRouter helper can filter a caller-supplied chat catalog.

## Not ported

The original port has the following additional limits.

- **`bedrock-converse-stream`** — needs AWS SigV4 plus Smithy event-stream
  binary framing. `Api::BedrockConverseStream` exists in `pi-core`, so nothing
  else has to change when it lands.
- **Codex WebSocket transport** — SSE only; `transport: websocket*` falls
  through to SSE. The largest single gap in the adapters.
- **Image generation** (`images*.ts`, `openrouter-images`) — `ImagesModel` is in
  `pi-core`; the adapters are not ported.
- **Cloudflare gateway/workers bindings**, and `compat.ts`'s legacy global API.
- **GitHub Copilot dynamic headers** (`api/github-copilot-headers.ts`) — only
  the bearer-auth branch exists.
- **`AgentHarness` durable operations** return `HarnessNotImplemented` in the
  retained scaffold. Use `Pi::agent()` for a working agent loop.
- **Google safety settings, structured output, grounding** — upstream sends none
  of these; typed pass-through options exist instead of invented behaviour.

## Remaining work

- **Google transport.** The Vertex ADC token exchange sends JSON. Google's
  canonical request format is URL-encoded form data. The Google stream reader
  handles SSE framing and still skips bare, unprefixed JSON error bodies.
- **`HttpError::Status` discards the raw error-body text.** Two adapters format
  their user-facing message from the untouched body and keep a transport shim to
  get at it. Add `body_text: String` and delete the shims.
- **`validate_tool_arguments` lives in `pi-http`.** Upstream has it in
  `packages/ai`, which maps to `pi-core`. It works where it is and moving it
  would churn several crates for no behavioural gain, so it stays until a third
  crate needs it.
- **`pi-agent` depends on `pi-session`** purely to re-export `AgentMessage`. If
  the agent loop is ever wanted without the session layer, that union belongs in
  `pi-core` next to `Message`.

### Duplication that is deliberate

Recorded so a future reader does not "fix" it:

- **`resolve_cache_retention`** exists in three adapters. Upstream duplicates it
  per adapter file too, and the `pi-messages` variant genuinely returns
  `Option<CacheRetention>`.
- **Two `pi_user_agent` renderings.** `pi-provider-openai` emits
  `pi (<os> <release>; <arch>)` per `utils/pi-user-agent.ts`; `pi_http::headers`
  emits `pi (<os> <arch>)`. Different strings, not a stale copy.
- **Two `format_provider_error`.** They take different inputs — a folded
  `AiError` vs a `NormalizedProviderError`.
