# pi-rs

Rust port of the [Pi agent harness](https://github.com/earendil-works/pi) SDK.

Embed the Pi agent loop, streaming model providers, tools and session storage
in a Rust application or a Swift host. The workspace contains 18 library crates.
Start with `pi-sdk` for the assembled runtime.

Originally extracted from [jhead/form](https://github.com/jhead/form/tree/675acde2d8021ae35ff6d20fec9091c02ae6e61e/pi-rs).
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

## Using it over FFI

The SDK is written to be called from Swift. Beyond the ordinary async API:

- **`pi_sdk::blocking`** — a `Runtime` you own plus `prompt_text_blocking`,
  `prompt_text_streaming` (callback per event) and `prompt_text_background`
  (returns a cancel handle). A Swift caller cannot poll or drop a Rust future,
  which is also why every cancellable call takes an explicit `AbortSignal`
  rather than relying on future cancellation.
- **`pi_sdk::json`** — strings in, strings out, for hosts that would rather
  bridge one function than thirty. Failure is always a `Response::Error` value,
  never a panic across the boundary.
- Every public type is owned, `Send + Sync + 'static` and serde-serializable,
  with no lifetimes or generic parameters in public signatures. Errors are flat
  enums with a stable `code()`.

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
