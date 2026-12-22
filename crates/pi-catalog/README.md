# pi-catalog

The generated model catalog and the provider registry.

Port of `packages/ai/src/{models,models-store,model-catalog}.ts` and
`packages/ai/src/providers/*.ts`.

| | |
|---|---|
| Embedded models | **1,747** across **42** chat provider shards |
| Built-in providers | **42** with chat models |
| Data schema version | 6 |
| Catalog revision | `sha256-109c544c66d7ceeec93957d423b614d61b72d4973edd8f45ca67ebeb7c090fb3` |

## What this crate does

- **`model_catalog`** — the generated models, embedded from `data/*.json` with
  `include_str!` and parsed once behind a `OnceLock`.
- **`providers`** — the built-in `Provider` descriptors: id, name, base URL,
  auth metadata, model list, and the api ids each provider's models use.
- **`registry`** — `ModelRegistry`: provider registration, model lookup and
  listing, filtering, `provider/model` reference resolution, and runtime
  registration of `Arc<dyn ApiClient>` adapters.
- **`models_store`** — persisted catalogs for dynamic providers.
- **`models`** — thinking-level and cost helpers for a single model.

## Registering adapters

`pi-catalog` has **no dependency on the `pi-provider-*` crates** — the
dependency runs the other way. A provider descriptor only names the api ids its
models use; the adapters are supplied at runtime, keyed by api id:

```rust
use std::sync::Arc;
use pi_catalog::ModelRegistry;

let registry = ModelRegistry::with_builtins();
registry.register_api(Arc::new(AnthropicMessagesApi::new(http)));  // keyed by ApiClient::api()
registry.register_api(Arc::new(OpenAiResponsesApi::new(http)));

let model = registry.find_model("anthropic/claude-sonnet-4-6").unwrap();
let client = registry.client_for_model(&model)?;
```

`register_api_as(api_id, client)` binds an adapter to an explicit id, which is
how an OpenAI-compatible gateway gets served under a custom api id.

Custom providers and models are added the same way at runtime, via
`set_provider`, `set_model` and `set_provider_models`.

`ModelRegistry` is internally synchronized: every method takes `&self`, so it
can be shared as `Arc<ModelRegistry>` and mutated from any thread.

## Refreshing the model data

The upstream checkout pins the public model catalog by SHA-256 in
`nix/model-catalog.json`. Starting at the Rust workspace root with upstream
cloned into `.upstream`, hydrate that exact revision with Node 22.18+.

```sh
revision=$(node -p 'require("./.upstream/nix/model-catalog.json").revision')
catalog=$(mktemp)
curl -fsSL "https://pi.dev/api/models/revisions/$revision?types=chat,image,classifier" -o "$catalog"
echo "${revision#sha256-}  $catalog" | shasum -a 256 -c - &&
  node .upstream/packages/ai/scripts/hydrate-model-catalog.ts "$catalog"
```

Copy the hydrated shards for the providers already present in
`crates/pi-catalog/data/`. When upstream ships additional providers, use its
`groupProviderModelData` and `createModelDataManifest` helpers from
`packages/ai/scripts/model-data.ts` to build the manifest over the vendored
shards. The upstream Google AI Ultra shard stays out of this set
until its adapter is supported. Run `cargo test -p pi-catalog` after copying.
The registry exposes chat entries. The 1.11.0 refresh uses the verified
GitHub source release archive and preserves the generated manifest timestamp.
Hydrating the revision JSON directly uses the Unix epoch timestamp.

Notes:

- The upstream manifest is a dotfile (`.manifest.json`); it is vendored as
  `manifest.json` so `include_str!` and `cargo package` treat it normally.
- Adding or removing a provider shard also means editing the `PROVIDER_DATA`
  table in `src/model_catalog.rs` and the descriptor table in `src/providers.rs`
  — both are explicit so the change shows up in review.
- `tests/model_data.rs` is the safety net. It asserts every entry deserializes
  into `pi_core::Model`, that each model matches the shard it ships in, that ids
  are unique per provider, that provider descriptors declare every api their
  models use, and that no compat key silently fails to bind (see below).
  Some tests pin specific models and prices ported from upstream's suite; a
  refresh that legitimately changes those needs the assertions updated too.

## Compat wire-shape guard

All compat keys the generated catalog uses bind to real `pi_core::ModelCompat`
fields; nothing falls through to `ModelCompat::extra`. The
`compat_wire_keys_all_bind_to_fields` test enforces that.

Watch out for initialisms when adding fields. `rename_all = "camelCase"` turns
`supports_openai_grammar_tools` into `supportsOpenaiGrammarTools`, which does not
match upstream's `supportsOpenAIGrammarTools` — that mismatch silently dropped
the flag on ~100 models until `pi-core` added an explicit
`#[serde(rename = "supportsOpenAIGrammarTools")]`. New keys with embedded
initialisms need the same treatment.
