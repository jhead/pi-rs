//! Port of `api/google-generative-ai.ts`.
//!
//! Upstream drives `@google/genai`; this speaks the same HTTP:
//! `POST {baseUrl}/models/{model}:streamGenerateContent?alt=sse` with the key in
//! `x-goog-api-key`. `model.baseUrl` already carries the API version, which is
//! why upstream sets the SDK's `apiVersion` to `""`.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;

use pi_core::api::ApiClient;
use pi_core::model::Model;
use pi_core::options::{SimpleStreamOptions, StreamOptions};
use pi_core::tool::Context;
use pi_core::{AiError, AssistantMessageEventStream};
use pi_http::client::HttpClient;

use crate::google_shared::resolve_thinking;
use crate::options::{GoogleOptions, GoogleStreamOptionsExt};
use crate::params::build_request_body;
use crate::stream::{start_stream, GoogleHttpRequest};
use pi_provider_common::simple_options::build_base_options;

pub const API: &str = "google-generative-ai";

/// The `google-generative-ai` adapter.
#[derive(Clone)]
pub struct GoogleGenerativeAiClient {
    http: Arc<HttpClient>,
}

impl Default for GoogleGenerativeAiClient {
    fn default() -> Self {
        Self::new()
    }
}

impl GoogleGenerativeAiClient {
    pub fn new() -> Self {
        Self {
            http: HttpClient::shared(),
        }
    }

    pub fn with_http_client(http: Arc<HttpClient>) -> Self {
        Self { http }
    }

    fn request_url(model: &Model) -> String {
        format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            model.base_url.trim_end_matches('/'),
            model.id
        )
    }

    fn headers(model: &Model, options: &StreamOptions) -> BTreeMap<String, String> {
        let mut headers: BTreeMap<String, String> = BTreeMap::new();
        headers.insert("Content-Type".into(), "application/json".into());
        if let Some(model_headers) = &model.headers {
            headers.extend(model_headers.clone());
        }
        if let Some(api_key) = &options.request.api_key {
            headers.insert("x-goog-api-key".into(), api_key.clone());
        }
        pi_http::merge_headers(headers, &options.request.headers)
    }

    fn build(
        model: &Model,
        context: &Context,
        options: &StreamOptions,
    ) -> Result<GoogleHttpRequest, AiError> {
        let api_key = options
            .request
            .api_key
            .as_deref()
            .filter(|key| !key.trim().is_empty());
        if api_key.is_none() {
            return Err(AiError::auth(format!(
                "No API key for provider: {}",
                model.provider
            )));
        }
        let google = GoogleOptions::from_stream_options(options);
        let body = build_request_body(model, context, options, &google)?;
        Ok(GoogleHttpRequest {
            url: Self::request_url(model),
            headers: Self::headers(model, options),
            body: serde_json::to_value(body)
                .map_err(|err| AiError::protocol(format!("cannot serialize request: {err}")))?,
        })
    }
}

#[async_trait]
impl ApiClient for GoogleGenerativeAiClient {
    fn api(&self) -> &str {
        API
    }

    async fn stream(
        &self,
        model: &Model,
        context: &Context,
        options: &StreamOptions,
    ) -> Result<AssistantMessageEventStream, AiError> {
        let (model, context, options) = (model.clone(), context.clone(), options.clone());
        let build = {
            let (model, context, options) = (model.clone(), context, options.clone());
            Box::pin(async move { Self::build(&model, &context, &options) })
        };
        Ok(start_stream(
            API,
            "Google",
            self.http.clone(),
            model,
            options,
            build,
        ))
    }

    async fn stream_simple(
        &self,
        model: &Model,
        context: &Context,
        options: &SimpleStreamOptions,
    ) -> Result<AssistantMessageEventStream, AiError> {
        let stream_options = build_base_options(model, context, options, None);
        let thinking = resolve_thinking(model, options)?;
        self.stream(
            model,
            context,
            &stream_options.with_google_thinking(thinking),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::GoogleThinking;
    use crate::wire::GoogleThinkingLevel;
    use pi_core::message::{Message, UserMessage};
    use pi_core::model::{Api, ThinkingBudgets, ThinkingLevel};

    fn model(id: &str) -> Model {
        let mut m = Model::new(
            id,
            Api::GoogleGenerativeAi,
            "google",
            "https://generativelanguage.googleapis.com/v1beta",
        );
        m.reasoning = true;
        m
    }

    fn simple(reasoning: Option<ThinkingLevel>) -> SimpleStreamOptions {
        SimpleStreamOptions {
            reasoning,
            ..Default::default()
        }
    }

    #[test]
    fn url_matches_the_sdk_path() {
        assert_eq!(
            GoogleGenerativeAiClient::request_url(&model("gemini-2.5-flash")),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn api_key_goes_in_the_goog_header() {
        let mut options = StreamOptions::default();
        options.request.api_key = Some("k".into());
        let headers = GoogleGenerativeAiClient::headers(&model("gemini-2.5-flash"), &options);
        assert_eq!(headers.get("x-goog-api-key").unwrap(), "k");
    }

    #[test]
    fn header_overrides_can_remove_a_default() {
        let mut options = StreamOptions::default();
        options.request.api_key = Some("k".into());
        options
            .request
            .headers
            .insert("x-goog-api-key".into(), None);
        let headers = GoogleGenerativeAiClient::headers(&model("gemini-2.5-flash"), &options);
        assert!(!headers.contains_key("x-goog-api-key"));
    }

    #[test]
    fn missing_api_key_is_an_auth_error() {
        let err = GoogleGenerativeAiClient::build(
            &model("gemini-2.5-flash"),
            &Context::new(vec![Message::User(UserMessage::text("hi"))]),
            &StreamOptions::default(),
        )
        .unwrap_err();
        assert_eq!(err.code(), "auth");
        assert!(err.message().contains("No API key for provider: google"));
    }

    #[test]
    fn no_reasoning_disables_thinking() {
        let thinking = resolve_thinking(&model("gemini-2.5-flash"), &simple(None)).unwrap();
        assert_eq!(thinking, GoogleThinking::disabled());
    }

    #[test]
    fn gemini_25_uses_token_budgets() {
        assert_eq!(
            resolve_thinking(&model("gemini-2.5-pro"), &simple(Some(ThinkingLevel::High))).unwrap(),
            GoogleThinking::with_budget(32768)
        );
        assert_eq!(
            resolve_thinking(
                &model("gemini-2.5-flash-lite"),
                &simple(Some(ThinkingLevel::Minimal))
            )
            .unwrap(),
            GoogleThinking::with_budget(512)
        );
        assert_eq!(
            resolve_thinking(
                &model("gemini-2.5-flash"),
                &simple(Some(ThinkingLevel::Minimal))
            )
            .unwrap(),
            GoogleThinking::with_budget(128)
        );
        // xhigh/max clamp to high.
        assert_eq!(
            resolve_thinking(&model("gemini-2.5-pro"), &simple(Some(ThinkingLevel::Max))).unwrap(),
            GoogleThinking::with_budget(32768)
        );
    }

    #[test]
    fn unknown_models_get_a_dynamic_budget() {
        assert_eq!(
            resolve_thinking(&model("gemini-1.5-pro"), &simple(Some(ThinkingLevel::Low))).unwrap(),
            GoogleThinking::with_budget(-1)
        );
    }

    #[test]
    fn custom_budgets_win() {
        let options = SimpleStreamOptions {
            reasoning: Some(ThinkingLevel::Low),
            thinking_budgets: Some(ThinkingBudgets {
                low: Some(999),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resolve_thinking(&model("gemini-2.5-pro"), &options).unwrap(),
            GoogleThinking::with_budget(999)
        );
    }

    #[test]
    fn gemini3_and_gemma4_use_thinking_levels() {
        assert_eq!(
            resolve_thinking(
                &model("gemini-3-pro-preview"),
                &simple(Some(ThinkingLevel::Minimal))
            )
            .unwrap(),
            GoogleThinking::with_level(GoogleThinkingLevel::Minimal)
        );
        assert_eq!(
            resolve_thinking(
                &model("gemini-3-pro-preview"),
                &simple(Some(ThinkingLevel::Medium))
            )
            .unwrap(),
            GoogleThinking::with_level(GoogleThinkingLevel::Medium)
        );
        assert_eq!(
            resolve_thinking(
                &model("gemini-3-flash-preview"),
                &simple(Some(ThinkingLevel::Medium))
            )
            .unwrap(),
            GoogleThinking::with_level(GoogleThinkingLevel::Medium)
        );
        assert_eq!(
            resolve_thinking(&model("gemma-4-27b"), &simple(Some(ThinkingLevel::Low))).unwrap(),
            GoogleThinking::with_level(GoogleThinkingLevel::Low)
        );
    }

    #[test]
    fn max_tokens_are_clamped_to_the_context_window() {
        let mut m = model("gemini-2.5-flash");
        m.context_window = 10_000;
        m.max_tokens = 8_192;
        let context = Context::new(vec![Message::User(UserMessage::text("hi"))]);
        let options = build_base_options(&m, &context, &simple(None), None);
        // 10_000 - ~1 - 4096 leaves less than the model cap.
        assert_eq!(options.max_tokens, Some(5_903));
    }

    /// The estimate is in UTF-16 code units, as JavaScript's `String.length` is.
    ///
    /// The copy this adapter used to carry counted UTF-8 bytes, so a CJK prompt
    /// was over-counted by roughly 3x and `max_tokens` came out far too small.
    #[test]
    fn max_tokens_are_sized_from_utf16_code_units() {
        let prompt = "日本語🙈🙉🙉🙈café".repeat(100);
        assert_eq!(prompt.encode_utf16().count(), 1_500);
        assert_eq!(prompt.len(), 3_000);

        let mut m = model("gemini-2.5-flash");
        m.context_window = 10_000;
        m.max_tokens = 8_192;
        let context = Context::new(vec![Message::User(UserMessage::text(prompt))]);
        let options = build_base_options(&m, &context, &simple(None), None);
        // 10_000 - ceil(1500 / 4) - 4096 safety = 5_529.
        assert_eq!(options.max_tokens, Some(5_529));
        // The abandoned byte count would have left 5_154.
        assert_ne!(options.max_tokens, Some(5_154));
    }
}
