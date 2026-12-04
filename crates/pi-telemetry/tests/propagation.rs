use pi_telemetry::{
    InMemoryTelemetryContext, SpanLink, SpanOptions, SpanOutcome, TelemetryContext,
    TelemetryPropagation,
};

#[test]
fn wire_carriers_continue_a_settled_remote_trace_and_link_across_recorders() {
    let sender = InMemoryTelemetryContext::new();
    let receiver = InMemoryTelemetryContext::new();
    let parent = sender.start_span(SpanOptions::new("parent"));
    parent.end(SpanOutcome::Success);
    let carrier = sender.inject(&parent).unwrap();
    let json = serde_json::to_string(&carrier).unwrap();
    let remote = receiver.extract(Some(serde_json::from_str(&json).unwrap()));
    let child = remote.start_span(SpanOptions::new("child"));
    child.add_link(SpanLink {
        context: carrier.clone(),
        attributes: Default::default(),
    });
    let span = &receiver.spans()[0];
    assert_eq!(span.parent_id, None);
    assert_eq!(span.parent_context.as_ref(), Some(&carrier));
    assert_eq!(span.context["pi-memory-trace"], carrier["pi-memory-trace"]);
    assert_ne!(span.context["pi-memory-scope"], carrier["pi-memory-scope"]);
    assert_eq!(span.links[0].context, carrier);
    let mut incomplete = carrier;
    incomplete.remove("pi-memory-trace");
    assert_eq!(receiver.extract(Some(incomplete)).carrier(), None);
}
