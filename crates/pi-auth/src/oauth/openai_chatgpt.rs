//! Direct OpenAI Responses API sign-in with a ChatGPT subscription.
//! The dynamically issued client ID must survive refreshes alongside the token.

use async_trait::async_trait;
use pi_core::{message::now_ms, options::AbortSignal};
use serde_json::{json, Map, Value};
use url::Url;

use crate::error::AuthError;
use crate::http::OAuthHttp;
use crate::interaction::LoginContext;
use crate::oauth::{generate_pkce, CallbackPage, CallbackParams, LoopbackCallback};
use crate::provider_auth::OAuthFlow;
use crate::types::{AuthEvent, ModelAuth, OAuthCredential, TextPrompt};

const AUTHORIZE: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN: &str = "https://auth.openai.com/api/accounts/oauth/token";
const RESOURCE: &str = "https://api.openai.com/v1";
pub(crate) const REDIRECT: &str = "http://127.0.0.1:1455/auth/callback";
const DIRECT_SCOPE: &str = "chatgpt.tokens.use.direct";
const SCOPE: &str = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";

pub struct OpenAIChatGPTOAuth {
    http: OAuthHttp,
    token_endpoint: String,
}

impl OpenAIChatGPTOAuth {
    pub fn new(http: OAuthHttp) -> Self {
        Self {
            http,
            token_endpoint: TOKEN.into(),
        }
    }

    /// Override the token endpoint for a local integration test.
    pub fn with_token_endpoint(mut self, url: String) -> Self {
        self.token_endpoint = url;
        self
    }

    async fn token(
        &self,
        body: &[(&str, &str)],
        signal: &AbortSignal,
    ) -> Result<Map<String, Value>, AuthError> {
        let response = self
            .http
            .post_form(&self.token_endpoint, body, &[], signal, None)
            .await?;
        if !response.ok() {
            return Err(AuthError::oauth(format!(
                "OpenAI OAuth token request failed ({})",
                response.status
            )));
        }
        response
            .json_object()
            .ok_or_else(|| AuthError::oauth("OpenAI OAuth token response must be an object"))
    }
}

fn credential(token: &Map<String, Value>, client_id: &str) -> Result<OAuthCredential, AuthError> {
    let field = |key| {
        token
            .get(key)
            .and_then(Value::as_str)
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| {
                AuthError::oauth(format!("OpenAI OAuth token response has invalid {key}"))
            })
    };
    let access = field("access_token")?;
    let refresh = field("refresh_token")?;
    let scopes: Vec<_> = field("scope")?.split_whitespace().collect();
    if !scopes.contains(&DIRECT_SCOPE) {
        return Err(AuthError::oauth(format!(
            "OpenAI OAuth grant did not include {DIRECT_SCOPE}"
        )));
    }
    let duration = token
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| AuthError::oauth("OpenAI OAuth token response has invalid expires_in"))?;
    Ok(OAuthCredential::new(
        access,
        refresh,
        now_ms().saturating_add((duration * 1000.0) as i64) - 180_000,
    )
    .with_extra("clientId", json!(client_id))
    .with_extra("scopes", json!(scopes)))
}

fn manual_callback(value: &str) -> Result<CallbackParams, AuthError> {
    let url = Url::parse(value.trim())
        .map_err(|_| AuthError::oauth("Paste the full callback URL from the browser"))?;
    let expected = Url::parse(REDIRECT).expect("static callback URL");
    if url.origin() != expected.origin() || url.path() != expected.path() {
        return Err(AuthError::oauth(format!(
            "The pasted callback URL must start with {REDIRECT}"
        )));
    }
    Ok(url.query_pairs().into_owned().collect())
}

#[async_trait]
impl OAuthFlow for OpenAIChatGPTOAuth {
    fn name(&self) -> &str {
        "OpenAI (ChatGPT subscription)"
    }
    fn is_subscription(&self) -> bool {
        true
    }
    fn login_label(&self) -> Option<&str> {
        Some("Sign in with ChatGPT")
    }

    async fn login(&self, ctx: &LoginContext) -> Result<OAuthCredential, AuthError> {
        ctx.throw_if_aborted()?;
        let device = ctx
            .device_id
            .as_deref()
            .and_then(|id| {
                let parsed = uuid::Uuid::parse_str(id).ok()?;
                id.eq_ignore_ascii_case(&parsed.to_string())
                    .then_some(parsed)
            })
            .ok_or_else(|| {
                AuthError::oauth(
                    "Sign in with ChatGPT requires a device ID (UUID) for this installation",
                )
            })?;
        let pkce = generate_pkce();
        let state = generate_pkce().verifier;
        let nonce = generate_pkce().verifier;
        // Embedded hosts can own the redirect. When the SDK owns it, bind first
        // so a busy port cannot send the browser into a different login.
        let mut callback = if ctx.local_callback_server {
            Some(
                LoopbackCallback::bind_default(
                    1455,
                    "/auth/callback",
                    CallbackPage {
                        success_message:
                            "OpenAI authentication completed. You can close this window.".into(),
                        expected_state: Some(state.clone()),
                    },
                )
                .await?,
            )
        } else {
            None
        };
        let mut url = Url::parse(AUTHORIZE).expect("static authorize URL");
        url.query_pairs_mut().extend_pairs([
            ("client_id", "dynamic_agent_client"),
            ("agent_name_hint", ctx.agent_name.as_deref().unwrap_or("Pi")),
            ("ext_agent_host_id", &format!("urn:uuid:{device}")),
            ("response_type", "code"),
            ("redirect_uri", REDIRECT),
            ("resource", RESOURCE),
            ("scope", SCOPE),
            ("state", &state),
            ("code_challenge", &pkce.challenge),
            ("code_challenge_method", "S256"),
            ("nonce", &nonce),
        ]);
        ctx.emit(AuthEvent::AuthUrl {
            url: url.to_string(),
            instructions: Some(
                "Complete sign-in in your browser. You can also paste the final redirect URL."
                    .into(),
            ),
        });
        let manual = async {
            let value = ctx
                .interaction
                .prompt_manual_code(
                    TextPrompt::new(
                        "Complete login in your browser, or paste the final redirect URL here:",
                    )
                    .placeholder(REDIRECT),
                )
                .await?;
            manual_callback(&value)
        };
        let params = tokio::select! {
            biased;
            _=ctx.signal.aborted()=> return Err(AuthError::Cancelled),
            callback=async {
                match callback.as_mut() {
                    Some(server)=>server.wait(&ctx.signal).await?.ok_or_else(||AuthError::oauth("OAuth callback did not complete.")),
                    None=>std::future::pending().await,
                }
            } =>callback?,
            manual=manual=>manual?,
        };
        if params.get("state") != Some(&state) {
            return Err(AuthError::oauth("OAuth state mismatch"));
        }
        if params.contains_key("error") {
            return Err(AuthError::oauth("ChatGPT authorization was denied"));
        }
        let code = params
            .get("code")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| AuthError::oauth("Missing authorization code"))?;
        let client = params
            .get("client_id")
            .map(|v| v.trim())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                AuthError::oauth("OpenAI registration callback did not contain an issued client ID")
            })?;
        ctx.progress("Exchanging authorization code for tokens...");
        let token = self
            .token(
                &[
                    ("grant_type", "authorization_code"),
                    ("client_id", client),
                    ("code", code),
                    ("code_verifier", &pkce.verifier),
                    ("redirect_uri", REDIRECT),
                    ("resource", RESOURCE),
                ],
                &ctx.signal,
            )
            .await?;
        if token
            .get("id_token")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
        {
            return Err(AuthError::oauth(
                "OpenAI OAuth token response did not contain an ID token",
            ));
        }
        credential(&token, client)
    }
    async fn refresh(
        &self,
        saved: &OAuthCredential,
        signal: AbortSignal,
    ) -> Result<OAuthCredential, AuthError> {
        let client = saved
            .extra_str("clientId")
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| {
                AuthError::oauth(
                    "Stored OpenAI OAuth credential does not contain an issued client ID",
                )
            })?;
        let token = self
            .token(
                &[
                    ("grant_type", "refresh_token"),
                    ("client_id", client),
                    ("refresh_token", &saved.refresh),
                    ("resource", RESOURCE),
                ],
                &signal,
            )
            .await?;
        credential(&token, client)
    }
    async fn to_auth(&self, credential: &OAuthCredential) -> Result<ModelAuth, AuthError> {
        Ok(ModelAuth::from_api_key(credential.access.clone()))
    }
}
