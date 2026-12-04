//! HTTP response hooks shared by the streaming adapters.
use pi_core::options::{OnResponse, ProviderResponse};
use pi_core::Model;
use pi_http::client::{JsonRequest, SseResponse};
use pi_http::{retry_attempts, HttpClient, HttpError, RetryPolicy};

/// Notify the host of each HTTP response, including rejected attempts before a retry.
pub async fn open_sse(
    client: &HttpClient,
    request: JsonRequest,
    policy: &RetryPolicy,
    model: &Model,
    on_response: Option<&OnResponse>,
) -> Result<SseResponse, HttpError> {
    let signal = request.signal.clone();
    retry_attempts(policy, signal.as_ref(), |_| {
        let request = request.clone();
        async move {
            let result = client.post_sse_reporting(request).await;
            if let Some(hook) = on_response {
                let received = match &result {
                    Ok(response) => Some((response.status, &response.headers)),
                    Err(failure) => match &failure.error {
                        HttpError::Status { status, .. } => Some((*status, &failure.headers)),
                        _ => None,
                    },
                };
                if let Some((status, headers)) = received {
                    hook(
                        &ProviderResponse {
                            status,
                            headers: headers.clone(),
                        },
                        model,
                    );
                }
            }
            result
        }
    })
    .await
}
