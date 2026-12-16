//! Port of `packages/ai/src/providers/openrouter-user-models.ts`.

use std::collections::HashMap;
use std::sync::Arc;

use pi_core::model::{ModelCost, ModelCostRates, ModelCostTier};
use pi_core::{AbortSignal, Model};
use pi_http::{HttpClient, HttpError, JsonRequest};
use serde::Deserialize;
use serde_json::Value;

const BASE_URL: &str = "https://openrouter.ai/api/v1";
const LIST_TIMEOUT_MS: u64 = 15_000;

#[derive(Deserialize)]
struct ModelList {
    data: Vec<Value>,
}

/// Limit an OpenRouter chat catalog to the models available to an API key.
///
/// Takes a caller-provided catalog and applies the account's token limits and
/// prices. The configured endpoint can be regional or proxied. With no key,
/// or if the endpoint returns 401, 403, or 404, returns the supplied catalog.
pub async fn personalize_openrouter_catalog(
    http: Arc<HttpClient>,
    catalog: Vec<Model>,
    api_key: Option<String>,
    base_url: Option<String>,
    signal: AbortSignal,
) -> Result<Vec<Model>, HttpError> {
    let Some(key) = api_key.filter(|key| !key.is_empty()) else {
        return Ok(catalog);
    };
    let base_url = base_url
        .as_deref()
        .unwrap_or(BASE_URL)
        .trim_end_matches('/');
    let request = JsonRequest::get(format!("{base_url}/models/user"))
        .header("Accept", "application/json")
        .header("Authorization", format!("Bearer {key}"))
        .timeout_ms(Some(LIST_TIMEOUT_MS))
        .signal(Some(signal));
    let response = match http.get_json(request).await {
        Ok(response) => response,
        Err(HttpError::Status {
            status: 401 | 403 | 404,
            ..
        }) => return Ok(catalog),
        Err(error) => return Err(error),
    };

    let list: ModelList = response.json()?;
    let allowed: HashMap<_, _> = list
        .data
        .iter()
        .filter_map(|entry| Some((entry.get("id")?.as_str()?, entry)))
        .collect();
    Ok(catalog
        .into_iter()
        .filter_map(|mut model| {
            let entry = allowed.get(model.id.as_str())?;
            model.context_window = positive_limit(&entry["top_provider"]["context_length"])
                .or_else(|| positive_limit(&entry["context_length"]))
                .unwrap_or(model.context_window);
            model.max_tokens = positive_limit(&entry["top_provider"]["max_completion_tokens"])
                .unwrap_or(model.max_tokens);
            if let Some(pricing) = entry.get("pricing").filter(|value| value.is_object()) {
                model.cost = model_cost(pricing);
            }
            Some(model)
        })
        .collect())
}

fn positive_limit(value: &Value) -> Option<u64> {
    value.as_u64().filter(|limit| *limit > 0)
}

fn model_cost(pricing: &Value) -> ModelCost {
    let rates = price_rates(pricing, &ModelCostRates::default());
    let tiers: Vec<_> = pricing["overrides"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|tier| {
            ["utc_start", "utc_end", "utc_days"]
                .iter()
                .all(|key| tier.get(*key).is_none())
        })
        .filter_map(|tier| {
            Some(ModelCostTier {
                input_tokens_above: tier["min_prompt_tokens"].as_u64()?,
                rates: price_rates(tier, &rates),
            })
        })
        .collect();
    ModelCost {
        rates,
        tiers: (!tiers.is_empty()).then_some(tiers),
    }
}

fn price_rates(pricing: &Value, fallback: &ModelCostRates) -> ModelCostRates {
    ModelCostRates {
        input: price_per_million(&pricing["prompt"], fallback.input),
        output: price_per_million(&pricing["completion"], fallback.output),
        cache_read: price_per_million(&pricing["input_cache_read"], fallback.cache_read),
        cache_write: price_per_million(&pricing["input_cache_write"], fallback.cache_write),
    }
}

fn price_per_million(value: &Value, fallback: f64) -> f64 {
    value
        .as_str()
        .and_then(|text| text.trim().parse::<f64>().ok())
        .filter(|price| *price >= 0.0)
        .map(|price| (price * 1_000_000_000_000.0).round() / 1_000_000.0)
        .filter(|price| price.is_finite())
        .unwrap_or(fallback)
}
