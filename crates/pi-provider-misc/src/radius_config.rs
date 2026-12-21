//! Chat catalog discovery from the Radius gateway's `/v1/config` endpoint.
//!
//! Port of the chat portion of `packages/ai/src/providers/radius-config.ts`.

use std::sync::Arc;

use pi_core::{AbortSignal, Api, Model};
use pi_http::{HttpClient, HttpError, JsonRequest};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

/// The chat models and recommendation from one authenticated Radius refresh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RadiusCatalog {
    pub models: Vec<Model>,
    #[serde(
        default,
        rename = "defaultModel",
        skip_serializing_if = "Option::is_none"
    )]
    pub default_model_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GatewayConfig {
    base_url: String,
    models: Vec<Value>,
    #[serde(default)]
    default_model: Value,
}

/// Fetch an account's current catalog using a bearer key for the given gateway.
///
/// Hosts own the refresh lifecycle. Clear any previous recommendation before
/// starting a refresh and keep the new recommendation in memory only.
pub async fn fetch_radius_catalog(
    http: Arc<HttpClient>,
    provider_id: String,
    gateway: String,
    api_key: String,
    signal: AbortSignal,
) -> Result<RadiusCatalog, HttpError> {
    if api_key.is_empty() {
        return Err(HttpError::InvalidRequest(
            "Radius catalog discovery requires a bearer key".into(),
        ));
    }
    let gateway = Url::parse(&gateway)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
        .ok_or_else(|| HttpError::InvalidRequest("Invalid Radius gateway URL".into()))?;
    let endpoint = gateway
        .join("/v1/config")
        .map_err(|_| HttpError::InvalidRequest("Invalid Radius config URL".into()))?;
    let response = http
        .get_json(
            JsonRequest::get(endpoint.to_string())
                .header("Accept", "application/json")
                .header("Authorization", format!("Bearer {api_key}"))
                .signal(Some(signal.clone())),
        )
        .await?;
    let config: GatewayConfig = response.json()?;
    let models: Vec<Model> = config
        .models
        .into_iter()
        .filter_map(|value| {
            let Value::Object(mut model) = value else {
                return None;
            };
            model.insert("provider".into(), Value::String(provider_id.clone()));
            model.insert("api".into(), Value::String(Api::PiMessages.as_str().into()));
            model.insert("baseUrl".into(), Value::String(config.base_url.clone()));
            serde_json::from_value(Value::Object(model)).ok()
        })
        .collect();
    let default_model_id = config
        .default_model
        .as_str()
        .filter(|id| models.iter().any(|model| model.id == *id))
        .map(str::to_owned);
    if signal.is_aborted() {
        return Err(HttpError::Aborted);
    }
    Ok(RadiusCatalog {
        models,
        default_model_id,
    })
}
