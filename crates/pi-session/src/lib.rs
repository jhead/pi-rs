//! Session state, the append-only JSONL store, branch/lane bookkeeping and
//! context compaction.
//!
//! Port of `.upstream/packages/agent/src/harness/session/` and
//! `harness/compaction/`.
//!
//! On `wasm32-unknown-unknown` only [`messages`] and the message re-exports are available.
//! This lets browser agents share the native wire format without a filesystem.
#![cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    doc = r#"
## Layout

| module | upstream |
|---|---|
| [`types`] | `session/types.ts` |
| [`state`] | `session/state.ts` |
| [`repo`] | the `SessionStorage` / `SessionRepo` / `SessionSearch` contracts |
| [`session`] | `session/session.ts` |
| [`memory`] | `session/memory.ts` |
| [`jsonl`] | `session/jsonl/*` |
| [`context`] | `session/context.ts` |
| [`reducer`] | `harness/reducer.ts` |
| [`messages`] | `harness/messages.ts` (the `AgentMessage` union) |
| [`compaction`] | `harness/compaction/*` |
| [`search`] | `search/scanning.ts` |
| [`testing`] | `session/testing/conformance.ts` |

## Compatibility

A JSONL file written by the TypeScript `pi` must load here, and files this
crate writes must load there. [`jsonl::codec`] documents the format and
`tests/jsonl_wire_compat.rs` pins it with a hand-built fixture.
"#
)]

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod compaction;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod context;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod error;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod jsonl;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod memory;
pub mod messages;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod reducer;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod repo;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod search;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod session;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod state;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod testing;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod types;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use error::{JsonlDecodeError, JsonlDecodeErrorKind, SessionError, SessionResult};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use jsonl::{JsonlSessionRepo, JsonlSessionStorage, JsonlV4Header};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use memory::{InMemorySessionRepo, InMemorySessionStorage};
pub use messages::{
    AgentMessage, BashExecutionMessage, BranchSummaryMessage, CompactionSummaryMessage,
    CustomMessage,
};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use repo::{
    BranchStore, EntryStore, IdGenerator, SearchBackend, SearchBackendRef, SessionRepo,
    SessionRepoRef, SessionSearchHit, SessionSearchOptions, SessionStorage, SessionStorageRef,
    Uuidv7Generator,
};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use session::Session;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use state::{SessionMutation, SessionState};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use types::*;
