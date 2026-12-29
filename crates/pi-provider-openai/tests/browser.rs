#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

//! Exercise the Responses wire format without an HTTP client or Tokio runtime.

use pi_core::{
    Api, AssistantMessage, AssistantMessageEvent as Event, AssistantMessageEventStream, Context,
    Message, Model, StopReason, StreamOptions, UserMessage,
};
use pi_http::SseParser;
use pi_provider_openai::openai_responses::build_body_for;
use pi_provider_openai::openai_responses_shared::ResponsesStreamProcessor;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
async fn responses_request_and_stream_use_the_host_transport() {
    let model = Model::new(
        "test",
        Api::OpenAiResponses,
        "openai",
        "https://example.invalid",
    );
    let context = Context::new(vec![Message::User(UserMessage::text("hello"))]);
    let body = build_body_for(&model, &context, &StreamOptions::default()).unwrap();
    assert_eq!(body["model"], "test");
    assert_eq!(body["stream"], true);
    assert_eq!(body["input"][0]["content"][0]["text"], "hello");

    let mut output = AssistantMessage::pending(model.api.as_str(), &model.provider, &model.id);
    let mut processor = ResponsesStreamProcessor::new(Default::default());
    let (sink, stream) = AssistantMessageEventStream::channel(8);
    let mut parser = SseParser::new();
    for chunk in include_bytes!("fixtures/responses_incomplete_length.sse").chunks(17) {
        for frame in parser.push_bytes(chunk) {
            if !frame.is_done_sentinel() {
                processor
                    .handle_event(&frame.json().unwrap(), &mut output, &model, &sink)
                    .await
                    .unwrap();
            }
        }
    }
    drop(sink);
    let mut events = Vec::new();
    let terminal = stream.for_each_event(|ev| events.push(ev.clone())).await;
    // The host emits Start and Done, the processor emits content events.
    assert!(terminal.is_none());
    assert!(matches!(
        events.as_slice(),
        [
            Event::TextStart { content_index: 0, .. },
            Event::TextDelta { content_index: 0, delta, .. }
        ] if delta == "truncated"
    ));
    assert!(processor.saw_terminal_response_event());
    assert_eq!(output.text(), "truncated");
    assert_eq!(output.stop_reason, StopReason::Length);
}
