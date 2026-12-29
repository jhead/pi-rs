#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

//! Drive the public, spawned loop from the JS event loop without a Tokio runtime.
//! Only the provider is scripted. No network, filesystem or real timers.

use std::sync::Arc;

use pi_agent::testing::{
    assistant_message, mock_model, text_message, tool_call, tool_use_message, value_schema, FnTool,
    Gate, ScriptedStream, Turn,
};
use pi_agent::{
    agent_loop, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, ToolExecutionMode,
    ToolResult,
};
use pi_core::{AbortHandle, StopReason};
use pi_tools::ToolError;
use serde_json::json;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn browser_clock_and_entropy_support_ordered_message_ids() {
    assert!(pi_core::now_ms() > 0);
    assert!(pi_core::uuidv7() < pi_core::uuidv7());
}

fn sequential() -> AgentLoopConfig {
    let mut config = AgentLoopConfig::new(mock_model());
    config.tool_execution = ToolExecutionMode::Sequential;
    config
}

#[wasm_bindgen_test]
async fn validates_calls_and_passes_both_receipts_to_the_next_turn() {
    let tool = FnTool::new(
        "echo",
        value_schema(),
        Arc::new(|args, _, _| {
            Box::pin(async move {
                // The provider sent a number. A malformed call must never get here.
                assert_eq!(args, json!({"value": "42"}));
                Ok(ToolResult::text(args["value"].as_str().unwrap()))
            })
        }),
    );
    let script = ScriptedStream::new(vec![
        Turn::Done(tool_use_message(vec![
            tool_call("valid", "echo", json!({"value": 42})),
            tool_call("invalid", "echo", json!({"other": true})),
        ])),
        Turn::Done(text_message("finished")),
    ]);
    let mut run = agent_loop(
        vec![AgentMessage::user_text("echo")],
        AgentContext {
            tools: vec![Arc::new(tool)],
            ..Default::default()
        },
        sequential(),
        None,
        script.clone().into_stream_fn(),
    );
    let events = run.collect_events().await;
    let messages = run.result().await.unwrap();
    assert_eq!(
        events.iter().map(AgentEvent::kind).collect::<Vec<_>>(),
        [
            "agent_start",
            "turn_start",
            "message_start",
            "message_end",
            "message_start",
            "message_end",
            "tool_execution_start",
            "tool_execution_end",
            "message_start",
            "message_end",
            "tool_execution_start",
            "tool_execution_end",
            "message_start",
            "message_end",
            "turn_end",
            "turn_start",
            "message_start",
            "message_end",
            "turn_end",
            "agent_end",
        ]
    );
    assert_eq!(messages.len(), 5);
    let valid = messages[2].as_tool_result().unwrap();
    assert_eq!(valid.tool_call_id, "valid");
    assert!(!valid.is_error);
    assert_eq!(valid.content[0].as_text().unwrap().text, "42");
    let invalid = messages[3].as_tool_result().unwrap();
    assert_eq!(invalid.tool_call_id, "invalid");
    assert!(invalid.is_error);
    assert!(invalid.content[0]
        .as_text()
        .unwrap()
        .text
        .starts_with("Validation failed for tool \"echo\":"));
    let requests = script.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].context.messages,
        messages[..4]
            .iter()
            .filter_map(AgentMessage::as_llm_message)
            .collect::<Vec<_>>()
    );
    assert_eq!(messages[4].as_assistant().unwrap().text(), "finished");
}

#[wasm_bindgen_test]
async fn abort_wakes_an_in_flight_tool_and_skips_the_next_call() {
    let (handle, signal) = AbortHandle::new();
    let started = Gate::new();
    let gate = started.clone();
    let tool = FnTool::new(
        "wait",
        value_schema(),
        Arc::new(move |args, _, signal| {
            assert_eq!(args["value"], "first");
            gate.open();
            Box::pin(async move {
                signal.unwrap().aborted().await;
                Err(ToolError::Aborted)
            })
        }),
    );
    let script = ScriptedStream::new(vec![
        Turn::Done(tool_use_message(vec![
            tool_call("one", "wait", json!({"value": "first"})),
            tool_call("two", "wait", json!({"value": "second"})),
        ])),
        Turn::Failed(assistant_message(vec![], StopReason::Aborted)),
    ]);
    let run = agent_loop(
        vec![AgentMessage::user_text("begin")],
        AgentContext {
            tools: vec![Arc::new(tool)],
            ..Default::default()
        },
        sequential(),
        Some(signal),
        script.into_stream_fn(),
    );
    // Wait for the spawned task itself to start the tool before interrupting it.
    started.wait().await;
    handle.abort();
    let messages = run.result().await.unwrap();
    let active = messages[2].as_tool_result().unwrap();
    let skipped = messages[3].as_tool_result().unwrap();
    assert!(active.is_error && active.duration_ms.is_some());
    assert!(skipped.is_error && skipped.duration_ms.is_none());
    assert_eq!(
        skipped.content[0].as_text().unwrap().text,
        "Operation aborted"
    );
    assert_eq!(
        messages[4].as_assistant().unwrap().stop_reason,
        StopReason::Aborted
    );
}
