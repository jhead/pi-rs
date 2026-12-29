# pi-rs

Rust port of the [Pi agent harness](https://github.com/earendil-works/pi) SDK.

Embed the Pi agent loop, streaming model providers, tools and session storage
in a Rust application or a Swift host. The workspace contains 18 library crates.
Start with `pi-sdk` for the assembled runtime.

The [upstream comparison and port status](TODO.md) track which changes from Pi
1.8.0-era main apply to this SDK and which session formats it supports.

## Quick start

With Rust 1.88 or later, add the facade to your application's `Cargo.toml`.

```toml
[dependencies]
pi-sdk = { git = "https://github.com/jhead/pi-rs", branch = "main" }
```

Inside a Tokio runtime with `ANTHROPIC_API_KEY` set, create an agent for your project.

```rust
use pi_sdk::Pi;

let pi = Pi::builder().with_builtin_providers().build()?;
let model = pi.resolve_model("anthropic/claude-sonnet-4-6").await?;

let agent = pi.agent()
    .model(model)
    .system_prompt("You are terse.")
    .tools(pi_sdk::tools::default_tools())
    .env(std::sync::Arc::new(pi_sdk::tools::LocalExecutionEnv::new("/path/to/project")))
    .build()?;

agent.prompt_text("What changed in the last commit?", vec![]).await?;
```

`cargo run -p pi-sdk --example end_to_end` runs the whole stack offline — a
scripted provider driving the agent loop through a real tool call, persisted to
SQLite and reloaded.

## Browser WebAssembly

Rust hosts targeting `wasm32-unknown-unknown` can depend directly on
`pi-agent` and `pi-core`. Supply a `StreamFn` for the model and register
`AgentTool` implementations for the capabilities the host exposes.
`agent_loop` and `agent_loop_continue` schedule work on the JavaScript
microtask queue. You can also await `run_agent_loop` directly. No Tokio
runtime is needed. The same event, tool validation, transcript and
`AbortSignal` contracts apply on both targets.

Browser hosts own network I/O and storage. Use
`AssistantMessageEventStream::channel` to send events from a local fetch
task without capturing JS handles in a `Send` future. For OpenAI Responses,
`pi-provider-openai` exposes `openai_responses::build_body_for` and
`openai_responses_shared::ResponsesStreamProcessor` for use with a host
transport. The native SDK facade, HTTP clients, session stores, filesystem
and process tools are outside this target.

The [agent test](crates/pi-agent/tests/browser.rs) runs a tool and feeds
its result back to a scripted provider. The [Responses test](crates/pi-provider-openai/tests/browser.rs)
decodes a stream from an offline fixture. Run both with Node.js and the
`wasm-bindgen-test-runner` matching the `wasm-bindgen` version in `Cargo.lock`.

```bash
rustup target add wasm32-unknown-unknown
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
  cargo test --locked --target wasm32-unknown-unknown -p pi-agent -p pi-provider-openai --test browser
```

## Using it over FFI

Swift hosts supply the FFI bindings. Two Rust modules support that bridge.

- **`pi_sdk::blocking`** — a `Runtime` you own plus `prompt_text_blocking`,
  `prompt_text_streaming` (callback per event) and `prompt_text_background`
  (returns a cancel handle). A Swift caller cannot poll or drop a Rust future,
  which is also why every cancellable call takes an explicit `AbortSignal`
  rather than relying on future cancellation.
- **`pi_sdk::json`** — strings in, strings out, for hosts that would rather
  bridge one function than thirty. Failure is always a `Response::Error` value,
  never a panic across the boundary.
- Messages, tool declarations and session events use owned, serde-serializable
  wire types. Host errors expose stable codes. Runtime handles and provider
  callbacks stay in Rust.

## Crates

| crate | what it is |
|---|---|
| `pi-core` | Shared wire types: messages, content, models, tools, the streaming event protocol, `ApiClient` |
| `pi-http` | HTTP/SSE transport shared by the provider adapters |
| `pi-catalog` | Model catalog and provider registry |
| `pi-auth` | Credential store, env resolution, OAuth flows |
| `pi-provider-common` | Message transform, option mapping, constrained sampling and cost logic every adapter shares |
| `pi-provider-anthropic` | `anthropic-messages` |
| `pi-provider-openai` | `openai-completions`, `openai-responses`, Azure, Codex |
| `pi-provider-google` | `google-generative-ai`, `google-vertex` |
| `pi-provider-misc` | `mistral-conversations`, `pi-messages`, the faux test provider |
| `pi-telemetry` | Telemetry contracts and the in-memory adapter |
| `pi-tools` | Built-in tools (bash, read, write, edit, search) and the fs/shell abstractions |
| `pi-session` | Session state, JSONL persistence, compaction |
| `pi-session-sqlite` | SQLite session backend |
| `pi-agent` | The agent loop and harness |
| `pi-protocol` | CBOR + framing for the session protocol |
| `pi-client` / `pi-server` | Session protocol over a Unix socket |
| `pi-sdk` | Facade that wires it all together |

## Compatibility

The original port targeted Pi's format-4 JSONL sessions, SQLite session
schema and version-1 CBOR socket protocol. Tests retain fixtures from the
original TypeScript implementation for all three. Current upstream uses
`pi-durable` and Chord. Hosts using this SDK can continue opening their
existing sessions and connecting to version-1 peers.

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

To compare sources, clone the TypeScript repository into `.upstream/`.
[AGENTS.md](AGENTS.md) describes the wire and FFI conventions.

## License

MIT, matching upstream. See [LICENSE](LICENSE); the upstream copyright notice is
retained there as the MIT terms require.
