//! Meta Muse device login. The identity token is retained to mint short-lived
//! inference API keys, matching upstream's `auth/oauth/meta.ts`.

use std::time::Duration;

use async_trait::async_trait;
use pi_core::{message::now_ms, options::AbortSignal};
use serde_json::{json, Map, Value};

use crate::error::AuthError;
use crate::http::{num_field, str_field, OAuthHttp};
use crate::interaction::LoginContext;
use crate::oauth::device_code::{poll_device_code_flow, DeviceCodePollOptions, PollResult};
use crate::oauth::shared::trusted_http_url;
use crate::provider_auth::OAuthFlow;
use crate::types::{AuthEvent, DeviceCode, ModelAuth, OAuthCredential};

const CLIENT_ID: &str = "1031625952748946";
const TIMEOUT: Option<Duration> = Some(Duration::from_secs(30));

pub struct MetaOAuth {
    http: OAuthHttp,
    auth_host: String,
    mint_url: String,
}

impl MetaOAuth {
    pub fn new(http: OAuthHttp) -> Self {
        Self {
            http,
            auth_host: "https://auth.meta.com".into(),
            mint_url: "https://api.meta.ai/muse-code/key".into(),
        }
    }

    async fn mint(
        &self,
        identity: &str,
        signal: &AbortSignal,
    ) -> Result<OAuthCredential, AuthError> {
        let bearer = format!("Bearer {identity}");
        let response = self
            .http
            .post_json(
                &self.mint_url,
                &json!({}),
                &[("Authorization", &bearer), ("x-api-version", "1.0.0")],
                signal,
                TIMEOUT,
            )
            .await?;
        let object = response.json_object().unwrap_or_default();
        if matches!(response.status, 401 | 403) {
            return Err(AuthError::oauth(format!(
                "Meta session expired (status {}). Sign in again.",
                response.status
            )));
        }
        if !response.ok() {
            return Err(AuthError::oauth(format!(
                "Meta API key mint failed with status {}{}",
                response.status,
                detail(&object)
            )));
        }
        let api_key = str_field(&object, "api_key").ok_or_else(|| {
            let action = str_field(&object, "action_url").and_then(|url| trusted_http_url(&url));
            AuthError::oauth(action.map_or_else(
                || "Meta did not issue an API key.".into(),
                |url| format!("Meta did not issue an API key. Complete setup at {url}"),
            ))
        })?;
        Ok(OAuthCredential::new(
            api_key,
            identity,
            now_ms() + 86_400_000,
        ))
    }
}

fn detail(object: &Map<String, Value>) -> String {
    ["error_description", "detail", "message", "error"]
        .iter()
        .find_map(|key| str_field(object, key))
        .map(|value| format!(": {value}"))
        .unwrap_or_default()
}

#[async_trait]
impl OAuthFlow for MetaOAuth {
    fn name(&self) -> &str {
        "Meta (Muse subscription)"
    }
    fn is_subscription(&self) -> bool {
        true
    }
    fn login_label(&self) -> Option<&str> {
        Some("Sign in with Meta")
    }

    async fn login(&self, ctx: &LoginContext) -> Result<OAuthCredential, AuthError> {
        ctx.throw_if_aborted()?;
        let response = self
            .http
            .post_form(
                &format!("{}/oidc/device/authorization/", self.auth_host),
                &[("client_id", CLIENT_ID)],
                &[],
                &ctx.signal,
                TIMEOUT,
            )
            .await?;
        let object = response.json_object().unwrap_or_default();
        if !response.ok() {
            return Err(AuthError::oauth(format!(
                "Meta device authorization failed with status {}{}",
                response.status,
                detail(&object)
            )));
        }
        let verification = ["verification_uri_complete", "verification_uri"]
            .iter()
            .find_map(|field| str_field(&object, field).and_then(|url| trusted_http_url(&url)));
        let (Some(user_code), Some(device_code), Some(verification_uri)) = (
            str_field(&object, "user_code"),
            str_field(&object, "device_code"),
            verification,
        ) else {
            return Err(AuthError::oauth(
                "Invalid Meta device authorization response",
            ));
        };
        let positive = |field| num_field(&object, field).filter(|x| x.is_finite() && *x > 0.0);
        let interval = positive("interval");
        let expires = positive("expires_in");
        ctx.emit(AuthEvent::DeviceCode(DeviceCode {
            user_code,
            verification_uri,
            verification_uri_complete: None,
            interval_seconds: interval.map(|v| v as u64),
            expires_in_seconds: expires.map(|v| v as u64),
        }));
        let token_url = format!("{}/oidc/device/token/", self.auth_host);
        let identity = poll_device_code_flow(
            DeviceCodePollOptions {
                interval_seconds: interval,
                expires_in_seconds: expires,
                wait_before_first_poll: true,
                signal: ctx.signal.clone(),
            },
            || async {
                let response = self
                    .http
                    .post_form(
                        &token_url,
                        &[
                            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                            ("device_code", &device_code),
                            ("client_id", CLIENT_ID),
                        ],
                        &[],
                        &ctx.signal,
                        TIMEOUT,
                    )
                    .await?;
                let object = response.json_object().unwrap_or_default();
                if let Some(value) = str_field(&object, "access_token").filter(|_| response.ok()) {
                    return Ok(PollResult::Complete(value));
                }
                Ok(match str_field(&object, "error").as_deref() {
                    Some("authorization_pending") => PollResult::Pending,
                    Some("slow_down") => PollResult::SlowDown {
                        interval_seconds: num_field(&object, "interval")
                            .filter(|v| v.is_finite() && *v > 0.0),
                    },
                    Some("access_denied") => PollResult::Failed {
                        message: "Meta login was denied.".into(),
                    },
                    Some("expired_token") => PollResult::Failed {
                        message: "Meta device authorization expired. Please restart login.".into(),
                    },
                    _ => PollResult::Failed {
                        message: format!(
                            "Meta device token request failed with status {}{}",
                            response.status,
                            detail(&object)
                        ),
                    },
                })
            },
        )
        .await?;
        ctx.progress("Enabling Meta Model API access...");
        self.mint(&identity, &ctx.signal).await
    }

    async fn refresh(
        &self,
        credential: &OAuthCredential,
        signal: AbortSignal,
    ) -> Result<OAuthCredential, AuthError> {
        self.mint(&credential.refresh, &signal).await
    }

    async fn to_auth(&self, credential: &OAuthCredential) -> Result<ModelAuth, AuthError> {
        Ok(ModelAuth::from_api_key(credential.access.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::{
        matchers::{header, method, path},
        Mock, MockServer, ResponseTemplate,
    };

    async fn flow(server: &MockServer, status: u16, body: Value) -> MetaOAuth {
        Mock::given(method("POST"))
            .and(path("/muse-code/key"))
            .and(header("authorization", "Bearer identity"))
            .and(header("x-api-version", "1.0.0"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .expect(1)
            .mount(server)
            .await;
        MetaOAuth {
            http: OAuthHttp::default(),
            auth_host: server.uri(),
            mint_url: format!("{}/muse-code/key", server.uri()),
        }
    }

    #[tokio::test]
    async fn device_login_exchanges_identity_for_an_inference_key() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/oidc/device/authorization/"))
            .and(wiremock::matchers::body_string_contains(CLIENT_ID))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "device_code":"device", "user_code":"CODE", "verification_uri":"https://auth.meta.com/device",
                "interval":1, "expires_in":30
            }))).expect(1).mount(&server).await;
        Mock::given(method("POST"))
            .and(path("/oidc/device/token/"))
            .and(wiremock::matchers::body_string_contains(
                "device_code=device",
            ))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"access_token":"identity"})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let flow = flow(&server, 200, json!({"api_key":"inference"})).await;
        let result = flow.login(&LoginContext::headless()).await.unwrap();
        assert_eq!(result.refresh, "identity");
        assert_eq!(result.access, "inference");
    }

    #[tokio::test]
    async fn refresh_mints_an_inference_key_and_retains_the_identity_token() {
        let server = MockServer::start().await;
        let flow = flow(&server, 200, json!({"api_key":"key"})).await;
        let before = now_ms();
        let credential = flow
            .refresh(
                &OAuthCredential::new("old", "identity", 0),
                AbortSignal::never(),
            )
            .await
            .unwrap();
        assert_eq!(credential.refresh, "identity");
        assert!(credential.expires >= before + 86_400_000);
        assert_eq!(
            flow.to_auth(&credential).await.unwrap().api_key.as_deref(),
            Some("key")
        );
    }

    #[tokio::test]
    async fn an_untrusted_setup_link_is_not_reported_to_the_host() {
        let server = MockServer::start().await;
        let flow = flow(&server, 200, json!({"action_url":"file:///untrusted"})).await;
        let error = flow
            .mint("identity", &AbortSignal::never())
            .await
            .unwrap_err();
        assert_eq!(
            error.message(),
            "oauth error: Meta did not issue an API key."
        );
    }
}
