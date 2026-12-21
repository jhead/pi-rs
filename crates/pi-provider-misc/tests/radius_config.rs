use pi_core::{AbortSignal, Api};
use pi_http::{HttpClient, HttpError};
use pi_provider_misc::fetch_radius_catalog;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn discovers_only_defaults_present_in_the_authenticated_chat_catalog() {
    let server = MockServer::start().await;
    let base_url = format!("{}/v1", server.uri());

    for (key, default, expected) in [
        (
            "first",
            json!("organization-only"),
            Some("organization-only"),
        ),
        ("second", json!("removed"), None),
        ("third", json!(42), None),
    ] {
        Mock::given(method("GET"))
            .and(path("/v1/config"))
            .and(header("Authorization", format!("Bearer {key}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "baseUrl": base_url,
                "defaultModel": default,
                "models": [
                    { "id": "malformed" },
                    {
                        "id": "organization-only",
                        "name": "Organization model",
                        "input": ["text"],
                        "reasoning": false,
                        "cost": { "input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0 },
                        "contextWindow": 32000,
                        "maxTokens": 4096
                    }
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let catalog = fetch_radius_catalog(
            HttpClient::shared(),
            "custom-radius".into(),
            base_url.clone(),
            key.into(),
            AbortSignal::never(),
        )
        .await
        .unwrap();
        assert_eq!(catalog.default_model_id.as_deref(), expected);
        assert_eq!(catalog.models.len(), 1);
        let model = &catalog.models[0];
        assert_eq!(model.id, "organization-only");
        assert_eq!(model.provider, "custom-radius");
        assert_eq!(model.api, Api::PiMessages);
        assert_eq!(model.base_url, base_url);
    }
}

#[tokio::test]
async fn missing_credentials_never_trigger_catalog_discovery() {
    let server = MockServer::start().await;
    let result = fetch_radius_catalog(
        HttpClient::shared(),
        "radius".into(),
        server.uri(),
        String::new(),
        AbortSignal::never(),
    )
    .await;

    assert!(matches!(result, Err(HttpError::InvalidRequest(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}
