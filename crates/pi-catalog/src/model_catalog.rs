//! The generated per-provider model catalogs, embedded at compile time.
//!
//! Upstream hydrates schema-v6 shards from its pinned catalog. Entries are
//! grouped by API and keyed by type and model ID. Only chat models participate
//! in this SDK's model registry. See the crate README for the refresh procedure.

use std::sync::OnceLock;

use indexmap::IndexMap;
use pi_core::model::{ModelThinkingLevel, ThinkingTokenBudgetField};
use pi_core::Model;
use serde::Deserialize;

/// One provider's generated catalog: the raw JSON text plus its provider id.
///
/// Kept as an explicit table rather than a build script so that the embedded
/// set is greppable and a refresh is a visible diff.
const PROVIDER_DATA: &[(&str, &str)] = &[
    (
        "amazon-bedrock",
        include_str!("../data/amazon-bedrock.json"),
    ),
    ("ant-ling", include_str!("../data/ant-ling.json")),
    ("anthropic", include_str!("../data/anthropic.json")),
    ("azure", include_str!("../data/azure.json")),
    ("baseten", include_str!("../data/baseten.json")),
    ("cerebras", include_str!("../data/cerebras.json")),
    (
        "cloudflare-ai-gateway",
        include_str!("../data/cloudflare-ai-gateway.json"),
    ),
    (
        "cloudflare-workers-ai",
        include_str!("../data/cloudflare-workers-ai.json"),
    ),
    ("deepseek", include_str!("../data/deepseek.json")),
    ("fireworks", include_str!("../data/fireworks.json")),
    (
        "github-copilot",
        include_str!("../data/github-copilot.json"),
    ),
    ("google-vertex", include_str!("../data/google-vertex.json")),
    ("google", include_str!("../data/google.json")),
    ("groq", include_str!("../data/groq.json")),
    ("huggingface", include_str!("../data/huggingface.json")),
    ("kimi-coding", include_str!("../data/kimi-coding.json")),
    ("meta", include_str!("../data/meta.json")),
    ("minimax-cn", include_str!("../data/minimax-cn.json")),
    ("minimax", include_str!("../data/minimax.json")),
    ("mistral", include_str!("../data/mistral.json")),
    ("moonshotai-cn", include_str!("../data/moonshotai-cn.json")),
    ("moonshotai", include_str!("../data/moonshotai.json")),
    ("nvidia", include_str!("../data/nvidia.json")),
    ("openai-codex", include_str!("../data/openai-codex.json")),
    ("openai", include_str!("../data/openai.json")),
    ("opencode-go", include_str!("../data/opencode-go.json")),
    ("opencode", include_str!("../data/opencode.json")),
    ("openrouter", include_str!("../data/openrouter.json")),
    (
        "qwen-token-plan-cn",
        include_str!("../data/qwen-token-plan-cn.json"),
    ),
    (
        "qwen-token-plan-individual-cn",
        include_str!("../data/qwen-token-plan-individual-cn.json"),
    ),
    (
        "qwen-token-plan-individual",
        include_str!("../data/qwen-token-plan-individual.json"),
    ),
    (
        "qwen-token-plan",
        include_str!("../data/qwen-token-plan.json"),
    ),
    ("radius", include_str!("../data/radius.json")),
    ("together", include_str!("../data/together.json")),
    (
        "vercel-ai-gateway",
        include_str!("../data/vercel-ai-gateway.json"),
    ),
    ("xai", include_str!("../data/xai.json")),
    (
        "xiaomi-token-plan-ams",
        include_str!("../data/xiaomi-token-plan-ams.json"),
    ),
    (
        "xiaomi-token-plan-cn",
        include_str!("../data/xiaomi-token-plan-cn.json"),
    ),
    (
        "xiaomi-token-plan-sgp",
        include_str!("../data/xiaomi-token-plan-sgp.json"),
    ),
    ("xiaomi", include_str!("../data/xiaomi.json")),
    ("zai-coding-cn", include_str!("../data/zai-coding-cn.json")),
    ("zai", include_str!("../data/zai.json")),
];

const MANIFEST: &str = include_str!("../data/manifest.json");

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Manifest {
    schema_version: u32,
    generated_at: String,
}

pub(crate) struct Catalog {
    /// Provider id -> models, both in generated order.
    pub(crate) by_provider: IndexMap<String, Vec<Model>>,
    pub(crate) generated_at: Option<String>,
    pub(crate) schema_version: u32,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum CatalogEntry {
    Chat(Box<Model>),
    #[serde(other)]
    Other,
}

// The 1.10.0 catalog pin predates the Qwen Token Plan fixes in upstream #13023.
fn apply_qwen_token_plan_thinking(model: &mut Model) {
    if !model.provider.starts_with("qwen-token-plan") || !model.reasoning {
        return;
    }

    match model.id.as_str() {
        "qwen3.8-flash"
        | "qwen3.8-max"
        | "kimi-k3.1-pro"
        | "deepseek-v4-flash-0731"
        | "deepseek-v4-pro"
        | "deepseek-v4-pro-0813"
        | "deepseek-v4.1-flash"
        | "deepseek-v4.1-flash-1017" => {
            if let Some(levels) = model
                .thinking_level_map
                .as_mut()
                .filter(|levels| levels.get(&ModelThinkingLevel::Off) == Some(&None))
            {
                levels.remove(&ModelThinkingLevel::Off);
            }
        }
        "qwen3.6-flash" | "qwen3.6-plus" | "qwen3.7-max" | "qwen3.7-plus" => {
            if let Some(compat) = model
                .compat
                .as_mut()
                .filter(|compat| compat.supports_reasoning_effort == Some(false))
            {
                compat
                    .thinking_token_budget_field
                    .get_or_insert(ThinkingTokenBudgetField::ThinkingBudget);
            }
        }
        _ => {}
    }
}

fn load() -> Catalog {
    let mut by_provider = IndexMap::with_capacity(PROVIDER_DATA.len());
    for (provider, json) in PROVIDER_DATA {
        // A parse failure here is a build-time data error, not a runtime
        // condition: the JSON ships inside the binary.
        let groups: IndexMap<String, IndexMap<String, CatalogEntry>> = serde_json::from_str(json)
            .unwrap_or_else(|e| panic!("embedded catalog for {provider} is malformed: {e}"));
        let models: Vec<Model> = groups
            .into_values()
            .flat_map(IndexMap::into_values)
            .filter_map(|entry| match entry {
                CatalogEntry::Chat(mut model) => {
                    apply_qwen_token_plan_thinking(&mut model);
                    Some(*model)
                }
                CatalogEntry::Other => None,
            })
            .collect();
        by_provider.insert((*provider).to_string(), models);
    }

    let manifest: Option<Manifest> = serde_json::from_str(MANIFEST).ok();
    Catalog {
        by_provider,
        generated_at: manifest.as_ref().map(|m| m.generated_at.clone()),
        schema_version: manifest.map(|m| m.schema_version).unwrap_or(0),
    }
}

pub(crate) fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(load)
}

/// Provider ids that ship a generated catalog, in generated order.
pub fn builtin_provider_ids() -> Vec<String> {
    catalog().by_provider.keys().cloned().collect()
}

/// Every generated model for one provider, in generated order.
pub fn builtin_models(provider: &str) -> Vec<Model> {
    catalog()
        .by_provider
        .get(canonical_provider_id(provider))
        .cloned()
        .unwrap_or_default()
}

/// Every generated model across all providers.
pub fn all_builtin_models() -> Vec<Model> {
    catalog()
        .by_provider
        .values()
        .flat_map(|models| models.iter().cloned())
        .collect()
}

/// One generated model by provider and model id.
pub fn builtin_model(provider: &str, id: &str) -> Option<Model> {
    catalog()
        .by_provider
        .get(canonical_provider_id(provider))?
        .iter()
        .find(|model| model.id == id)
        .cloned()
}

/// Total number of embedded models.
pub fn builtin_model_count() -> usize {
    catalog().by_provider.values().map(Vec::len).sum()
}

/// ISO-8601 timestamp stamped into the data by the upstream generator.
pub fn builtin_model_data_generated_at() -> Option<String> {
    catalog().generated_at.clone()
}

/// Schema version of the embedded data, as recorded by the upstream generator.
pub fn builtin_model_data_schema_version() -> u32 {
    catalog().schema_version
}

// Preserve model references written before upstream renamed the Azure provider.
pub(crate) fn canonical_provider_id(provider: &str) -> &str {
    match provider {
        "azure-openai-responses" => "azure",
        _ => provider,
    }
}
