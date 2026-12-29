#![cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]

use pi_core::{AbortSignal, Api, Model};
use pi_http::HttpClient;
use pi_provider_openai::openrouter_user_models::personalize_openrouter_catalog;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn model(id: &str) -> Model {
    Model::new(
        id,
        Api::OpenAiCompletions,
        "openrouter",
        "https://openrouter.ai/api/v1",
    )
}

#[tokio::test]
async fn keeps_only_allowed_models_with_account_limits_and_prices() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/regional/v1/models/user"))
        .and(header("Authorization", "Bearer account-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "allowed",
                    "context_length": 80_000,
                    "top_provider": { "context_length": 64_000, "max_completion_tokens": 0 },
                    "pricing": {
                        "prompt": "0.0000015",
                        "completion": "0.000004",
                        "input_cache_read": "-1",
                        "overrides": [
                            { "min_prompt_tokens": 32_000, "prompt": "0.000003" },
                            { "utc_start": 1, "min_prompt_tokens": 48_000, "prompt": "0.000006" }
                        ]
                    }
                },
                { "id": "fallback", "context_length": 0, "top_provider": null },
                { "id": "not-in-catalog" },
                { "id": 123 }
            ]
        })))
        .expect(1)
        .mount(&server)
        .await;

    let original = model("fallback");
    let models = personalize_openrouter_catalog(
        HttpClient::shared(),
        vec![original.clone(), model("blocked"), model("allowed")],
        Some("account-key".to_string()),
        Some(format!("{}/regional/v1/", server.uri())),
        AbortSignal::never(),
    )
    .await
    .unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0], original);
    assert_eq!(models[1].id, "allowed");
    assert_eq!(models[1].context_window, 64_000);
    assert_eq!(models[1].max_tokens, model("allowed").max_tokens);
    assert_eq!(models[1].rates_for(32_000).input, 1.5);
    assert_eq!(models[1].rates_for(50_000).input, 3.0);
    assert_eq!(models[1].rates_for(50_000).output, 4.0);
    assert_eq!(models[1].rates_for(50_000).cache_read, 0.0);
}

#[tokio::test]
async fn keeps_the_catalog_when_the_endpoint_does_not_support_the_key() {
    let server = MockServer::start().await;
    let original = vec![model("retained")];
    for status in [401, 403, 404] {
        let key = format!("key-{status}");
        Mock::given(method("GET"))
            .and(path("/models/user"))
            .and(header("Authorization", format!("Bearer {key}")))
            .respond_with(ResponseTemplate::new(status))
            .expect(1)
            .mount(&server)
            .await;
        let models = personalize_openrouter_catalog(
            HttpClient::shared(),
            original.clone(),
            Some(key),
            Some(server.uri()),
            AbortSignal::never(),
        )
        .await
        .unwrap();
        assert_eq!(models, original);
    }
}
