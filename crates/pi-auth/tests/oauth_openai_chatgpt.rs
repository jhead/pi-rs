//! Direct ChatGPT sign-in uses a different client and token grant from Codex.
mod support;

use pi_auth::{LoginContext, OAuthFlow, OAuthHttp, OpenAIChatGPTOAuth};
use pi_core::AbortSignal;
use serde_json::json;
use support::TestInteraction;
use wiremock::{
    matchers::{body_string_contains, method},
    Mock, MockServer, ResponseTemplate,
};

const DEVICE: &str = "11330765-a930-4809-ab98-82ce292e7555";
const REDIRECT: &str = "http://127.0.0.1:1455/auth/callback";

#[tokio::test]
async fn direct_sign_in_uses_the_issued_client_id_on_login_and_refresh() {
    let server = MockServer::start().await;
    for (grant, key) in [
        ("authorization_code", "first"),
        ("refresh_token", "rotated"),
    ] {
        Mock::given(method("POST")).and(body_string_contains(format!("grant_type={grant}"))).and(body_string_contains("client_id=issued"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token":key,"refresh_token":"refresh","expires_in":3600,"id_token":"id","scope":"openid chatgpt.tokens.use.direct"
            }))).expect(1).mount(&server).await;
    }
    let flow = OpenAIChatGPTOAuth::new(OAuthHttp::default()).with_token_endpoint(server.uri());
    let (_, mut ctx) = TestInteraction::new()
        .with_manual_answer(|recorded| {
            assert_eq!(
                recorded.query_param("client_id").as_deref(),
                Some("dynamic_agent_client")
            );
            assert_eq!(
                recorded.query_param("agent_name_hint").as_deref(),
                Some("Test host")
            );
            assert_eq!(
                recorded.query_param("ext_agent_host_id"),
                Some(format!("urn:uuid:{DEVICE}"))
            );
            assert_eq!(
                recorded.query_param("code_challenge_method").as_deref(),
                Some("S256")
            );
            Ok(format!(
                "{REDIRECT}?state={}&code=code&client_id=issued",
                recorded.query_param("state").unwrap()
            ))
        })
        .into_context();
    ctx.device_id = Some(DEVICE.into());
    ctx.agent_name = Some("Test host".into());
    let saved = flow.login(&ctx).await.unwrap();
    assert_eq!(saved.extra_str("clientId"), Some("issued"));
    let renewed = flow.refresh(&saved, AbortSignal::never()).await.unwrap();
    assert_eq!(
        flow.to_auth(&renewed).await.unwrap().api_key.as_deref(),
        Some("rotated")
    );
}

#[tokio::test]
async fn login_requires_an_installation_uuid_and_rejects_foreign_redirects() {
    let flow = OpenAIChatGPTOAuth::new(OAuthHttp::default());
    assert!(flow
        .login(&LoginContext::headless())
        .await
        .unwrap_err()
        .message()
        .contains("device ID"));
    let (_, mut ctx) = TestInteraction::new()
        .with_manual_answer(|recorded| {
            Ok(format!(
                "https://example.test/auth/callback?state={}&code=code&client_id=issued",
                recorded.query_param("state").unwrap()
            ))
        })
        .into_context();
    ctx.device_id = Some(DEVICE.into());
    assert!(flow
        .login(&ctx)
        .await
        .unwrap_err()
        .message()
        .contains("pasted callback URL"));
}
