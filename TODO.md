# Upstream comparison and port status

The extraction commit reproduces all 407 tracked files from the [original Rust
workspace](https://github.com/jhead/form/tree/675acde2d8021ae35ff6d20fec9091c02ae6e61e/pi-rs).
The original TypeScript SDK sources match `d3ab2af96` (0.84.2-era main).
The December 4, 2026 review covers the next 5,248 upstream commits through
`41ceb4da7` (1.8.0-era main). [Upstream comparison](https://github.com/earendil-works/pi/compare/d3ab2af969d64997338253c9151190aa1bc33580...41ceb4da736e18d7df8b5c0eef7479a23b2cd629)

## Changes in the standalone SDK

| Area | Updates |
| --- | --- |
| Agent and tools | Request preparation, turn completion hooks, queue previews, consistent results for aborted tool batches, tool timing, and single-object edit arguments |
| Models and credentials | 1,666 chat models from the verified schema-6 catalog, current thinking and input limits, rotated OAuth token persistence, account-directed Copilot enrollment, and Meta device sign-in |
| Provider streaming | Streamed tool calls retain parse errors, SSE preserves arbitrary chunk boundaries, HTTP response hooks see rejected requests, and model adapters honor current reasoning, caching and tool capabilities |
| Storage | JSONL discovery reads headers, new sessions become visible atomically, and SQLite discovery skips unreadable metadata while opening a specific session reports errors |
| Telemetry | Trace context propagation and links, counters and histograms, and queries over the in-memory trace and metric store |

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
federation are separate from the existing Messages and OAuth paths.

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

- **`pi-http` gaps the Google adapter worked around.** No form-encoded request
  bodies (Google's OAuth token endpoint canonically wants
  `application/x-www-form-urlencoded`; it accepts JSON, so this is risk rather
  than breakage), and no raw byte-stream accessor beside `post_sse`. The second
  is a real correctness gap: `@google/genai` framing also splits on `\r\r` and
  can emit a bare un-prefixed JSON error body mid-stream, which the SSE layer
  silently skips. Add `HttpClient::post_bytes` and rewire the Google adapter —
  that also retires `pi-provider-misc`'s `support/http_stream.rs` shim.
- **`HttpError::Status` discards the raw error-body text.** Two adapters format
  their user-facing message from the untouched body and keep a transport shim to
  get at it. Add `body_text: String` and delete the shims.
- **`validate_tool_arguments` lives in `pi-http`.** Upstream has it in
  `packages/ai`, which maps to `pi-core`. It works where it is and moving it
  would churn three crates for no behavioural gain, so it stays until a third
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
