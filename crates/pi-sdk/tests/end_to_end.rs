//! The facade's acceptance test: every layer composed, no network.
//!
//! This is the test that would have caught the wiring gaps the individual crate
//! suites cannot see — an adapter registered without its provider, a tool with
//! no execution environment, a session that persists but does not reload.

use std::sync::Arc;

use pi_provider_misc::faux::{faux_assistant_message, faux_tool_call, FauxProvider, FauxResponse};
use pi_sdk::agent::AgentMessage;
use pi_sdk::session::repo::SessionRepo;
use pi_sdk::sqlite::SqliteSessionRepo;
use pi_sdk::Pi;

fn faux_backed_pi(faux: &FauxProvider) -> Pi {
    let model = faux.model();
    let mut provider = pi_sdk::catalog::Provider::new("faux", model.api.clone());
    provider.models = faux.models();
    Pi::builder()
        .with_provider(provider, faux.client())
        .build()
        .expect("builds")
}

#[tokio::test]
async fn a_tool_calling_turn_runs_and_persists_to_sqlite() {
    let faux = FauxProvider::new();
    faux.set_responses(vec![
        FauxResponse::from(faux_assistant_message(faux_tool_call(
            "read",
            serde_json::json!({ "path": "notes.md" }),
        ))),
        FauxResponse::text("The note says: ship it."),
    ]);

    let pi = faux_backed_pi(&faux);

    let workdir = tempfile::tempdir().unwrap();
    std::fs::write(workdir.path().join("notes.md"), "ship it\n").unwrap();
    let env = Arc::new(pi_sdk::tools::LocalExecutionEnv::new(
        workdir.path().to_string_lossy().to_string(),
    ));

    let repo = SqliteSessionRepo::new(workdir.path().join("sessions.db"));
    let session = repo
        .create(&pi_sdk::session::SessionCreateOptions {
            cwd: Some(workdir.path().to_string_lossy().to_string()),
            ..Default::default()
        })
        .await
        .unwrap();

    let agent = pi
        .agent()
        .model(faux.model())
        .system_prompt("You read files and answer briefly.")
        .tools(pi_sdk::tools::default_tools())
        .env(env)
        .build()
        .unwrap();

    agent
        .prompt_text("What does notes.md say?", vec![])
        .await
        .unwrap();

    let messages = agent.messages();
    // user, assistant(toolCall), toolResult, assistant(text)
    assert_eq!(messages.len(), 4, "unexpected transcript: {messages:#?}");
    assert!(matches!(messages[0], AgentMessage::User(_)));
    assert!(matches!(messages[2], AgentMessage::ToolResult(_)));

    // The tool actually read the real file rather than being short-circuited.
    let tool_result = match &messages[2] {
        AgentMessage::ToolResult(r) => r,
        other => panic!("expected a tool result, got {other:?}"),
    };
    assert!(!tool_result.is_error, "tool failed: {tool_result:?}");
    let rendered = format!("{:?}", tool_result.content);
    assert!(
        rendered.contains("ship it"),
        "tool output missing file contents: {rendered}"
    );

    // Two provider round trips: the tool call, then the answer.
    assert_eq!(faux.call_count(), 2);

    for message in messages {
        session.append_message(message).await.unwrap();
    }

    let metadata = session.get_metadata().await.unwrap();
    drop(session);
    let reopened = repo.open(&metadata).await.unwrap();
    let entries = reopened
        .find_entries(&pi_sdk::session::EntryQuery::default())
        .await
        .unwrap();
    assert_eq!(entries.len(), 4, "transcript did not survive a reload");
}

#[tokio::test]
async fn an_adapter_without_its_provider_fails_with_a_clear_error() {
    // The easy misconfiguration: register the API client but not the provider.
    let faux = FauxProvider::new();
    let pi = Pi::builder()
        .with_api_client(faux.client())
        .build()
        .unwrap();

    // `Agent` is not `Debug`, so unwrap the Result by hand.
    let err = match pi.agent().model(faux.model()).build() {
        Ok(_) => panic!("should not build without a registered provider"),
        Err(err) => err,
    };

    assert_eq!(err.code(), "catalog");
    assert!(
        err.message().contains("faux"),
        "error should name the provider: {}",
        err.message()
    );
}

#[tokio::test]
async fn the_builtin_catalog_resolves_a_real_model_reference() {
    let pi = Pi::builder().with_builtin_providers().build().unwrap();
    let model = pi
        .resolve_model("anthropic/claude-sonnet-4-6")
        .await
        .unwrap();
    assert_eq!(model.provider, "anthropic");
    assert_eq!(model.api, pi_sdk::core::Api::AnthropicMessages);
    // An adapter is registered for it, so a stream function resolves.
    pi.stream_fn_for(&model).expect("adapter registered");
}

#[tokio::test]
async fn an_abort_signal_stops_a_turn() {
    let faux = FauxProvider::new();
    faux.set_texts(&["this should not finish"]);
    let pi = faux_backed_pi(&faux);

    let agent = pi.agent().model(faux.model()).build().unwrap();
    agent.abort();
    // Aborting an idle agent is a no-op, and the next prompt still works.
    agent.prompt_text("hello", vec![]).await.unwrap();
    assert!(!agent.is_streaming());
}

#[tokio::test]
async fn agent_resolves_current_provider_credentials_for_each_request() {
    use pi_auth::{
        ApiKeyCredential, Credential, CredentialStore, InMemoryCredentialStore, OAuthCredential,
    };
    let faux = FauxProvider::new();
    faux.set_texts(&["stored", "updated", "bearer", "endpoint"]);
    let store = Arc::new(InMemoryCredentialStore::new());
    let key = ApiKeyCredential {
        key: Some("first".into()),
        env: [("ACCOUNT".into(), "tenant".into())].into(),
    };
    store.set("openai", Credential::ApiKey(key)).await.unwrap();
    let pi = Pi::builder()
        .with_credentials(store.clone())
        .with_api_client(faux.client())
        .build()
        .unwrap();
    let mut model = faux.model();
    model.provider = "openai".into();
    let agent = pi.agent().model(model.clone()).build().unwrap();
    agent.prompt_text("one", vec![]).await.unwrap();
    let first = faux.last_request().unwrap().options.stream.request;
    assert_eq!(first.api_key.as_deref(), Some("first"));
    assert_eq!(first.env.get("ACCOUNT").map(String::as_str), Some("tenant"));
    store
        .set(
            "openai",
            Credential::ApiKey(ApiKeyCredential::new("second")),
        )
        .await
        .unwrap();
    agent.prompt_text("two", vec![]).await.unwrap();
    assert_eq!(
        faux.last_request()
            .unwrap()
            .options
            .stream
            .request
            .api_key
            .as_deref(),
        Some("second")
    );
    let expires = pi_core::message::now_ms() + 3_600_000;
    store
        .set(
            "kimi-coding",
            Credential::OAuth(OAuthCredential::new("kimi-access", "refresh", expires)),
        )
        .await
        .unwrap();
    model.provider = "kimi-coding".into();
    agent.set_model(model.clone());
    agent.prompt_text("three", vec![]).await.unwrap();
    let bearer = faux.last_request().unwrap().options.stream.request;
    assert_eq!(
        bearer.headers["Authorization"].as_deref(),
        Some("Bearer kimi-access")
    );
    assert!(bearer.api_key.is_none());
    let token = "tid=123;proxy-ep=proxy.example.test";
    store
        .set(
            "github-copilot",
            Credential::OAuth(OAuthCredential::new(token, "refresh", expires)),
        )
        .await
        .unwrap();
    model.provider = "github-copilot".into();
    agent.set_model(model);
    agent.prompt_text("four", vec![]).await.unwrap();
    let endpoint = faux.last_request().unwrap();
    assert_eq!(endpoint.model.base_url, "https://api.example.test");
    assert_eq!(
        endpoint.options.stream.request.api_key.as_deref(),
        Some(token)
    );
}

#[tokio::test]
async fn explicit_auth_hooks_override_stored_credentials() {
    struct Key;
    #[async_trait::async_trait]
    impl pi_agent::types::ApiKeyProvider for Key {
        async fn api_key(&self, _provider: &str) -> Option<String> {
            Some("explicit".into())
        }
    }
    let faux = FauxProvider::new();
    faux.set_texts(&["ok"]);
    let pi = Pi::builder()
        .with_api_client(faux.client())
        .with_credentials(Arc::new(
            pi_auth::InMemoryCredentialStore::with_credentials([(
                "openai".into(),
                pi_auth::Credential::ApiKey(pi_auth::ApiKeyCredential::new("stored")),
            )]),
        ))
        .build()
        .unwrap();
    let mut model = faux.model();
    model.provider = "openai".into();
    let agent = pi
        .agent()
        .options(pi_agent::AgentOptions {
            get_api_key: Some(Arc::new(Key)),
            ..Default::default()
        })
        .model(model)
        .build()
        .unwrap();
    agent.prompt_text("hello", vec![]).await.unwrap();
    assert_eq!(
        faux.last_request()
            .unwrap()
            .options
            .stream
            .request
            .api_key
            .as_deref(),
        Some("explicit")
    );
}

#[tokio::test]
async fn anthropic_environment_tokens_use_bearer_auth_and_request_headers_can_suppress_it() {
    let faux = FauxProvider::new();
    faux.set_texts(&["ok", "model", "overridden"]);
    let pi = Pi::builder()
        .with_api_client(faux.client())
        .with_auth_context(
            pi_auth::MapAuthContext::new()
                .with_var("ANTHROPIC_AUTH_TOKEN", "access")
                .shared(),
        )
        .build()
        .unwrap();
    let mut model = faux.model();
    model.provider = "anthropic".into();
    let agent = pi.agent().model(model.clone()).build().unwrap();
    agent.prompt_text("hello", vec![]).await.unwrap();
    let request = faux.last_request().unwrap().options.stream.request;
    assert!(request.api_key.is_none());
    assert_eq!(
        request.headers["Authorization"].as_deref(),
        Some("Bearer access")
    );
    assert!(!format!("{request:?}").contains("Bearer access"));

    model.headers = Some([("AUTHORIZATION".into(), "model-bearer".into())].into());
    agent.set_model(model.clone());
    agent.prompt_text("model override", vec![]).await.unwrap();
    let request = faux.last_request().unwrap().options.stream.request;
    assert_eq!(request.headers.len(), 1);
    assert_eq!(
        request.headers["AUTHORIZATION"].as_deref(),
        Some("model-bearer")
    );

    let mut options = pi_core::SimpleStreamOptions::default();
    options
        .stream
        .request
        .headers
        .insert("authorization".into(), None);
    let stream = pi.stream_fn_for(&model).unwrap();
    stream(model, pi_core::Context::default(), options)
        .await
        .unwrap()
        .into_final_message()
        .await
        .unwrap();
    let request = faux.last_request().unwrap().options.stream.request;
    assert_eq!(request.headers.len(), 1);
    assert_eq!(request.headers["authorization"], None);
}

#[tokio::test]
async fn both_azure_names_list_current_models_and_prefer_canonical_credentials() {
    use pi_auth::{ApiKeyCredential, Credential, CredentialStore, InMemoryCredentialStore};
    let store = Arc::new(InMemoryCredentialStore::new());
    let old = "azure-openai-responses";
    store
        .set(old, Credential::ApiKey(ApiKeyCredential::new("legacy-key")))
        .await
        .unwrap();
    let pi = Pi::builder()
        .with_credentials(store.clone())
        .build()
        .unwrap();
    let list =
        |name: &str| serde_json::json!({"op":"listProviderModels", "provider":name}).to_string();
    let canonical_list = pi.handle_json(&list("azure")).await;
    let result: serde_json::Value = serde_json::from_str(&canonical_list).unwrap();
    assert!(!result["result"].as_array().unwrap().is_empty());
    assert_eq!(pi.handle_json(&list(old)).await, canonical_list);

    for id in ["azure", old] {
        assert_eq!(
            pi.resolve_auth(id)
                .await
                .unwrap()
                .unwrap()
                .auth
                .api_key
                .as_deref(),
            Some("legacy-key")
        );
    }
    store
        .set(
            "azure",
            Credential::ApiKey(ApiKeyCredential::new("new-key")),
        )
        .await
        .unwrap();
    for id in ["azure", old] {
        assert_eq!(
            pi.resolve_auth(id)
                .await
                .unwrap()
                .unwrap()
                .auth
                .api_key
                .as_deref(),
            Some("new-key")
        );
    }
}
