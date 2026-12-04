use pi_telemetry::*;

#[tokio::test]
async fn queries_settled_traces_as_complete_pages_and_round_trips_wire_rows() {
    let recorder = InMemoryTelemetryContext::new();
    let first = recorder.start_span("one".into());
    let child = first.start_span(SpanOptions::new("child").with_attribute("phase", "scan"));
    child.add_event("idle", Default::default());
    child.end(SpanOutcome::Failure(None));
    first.end(SpanOutcome::Success);
    recorder.in_span("two".into(), |_| ());
    let open = recorder.start_span("open".into());
    let first_page = recorder
        .find_traces(TraceQuery {
            limit: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(first_page.traces.len(), 1);
    let next = recorder
        .find_traces(TraceQuery {
            cursor: first_page.cursor,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(next.traces.len(), 1);
    assert_ne!(next.traces[0].trace_id, first_page.traces[0].trace_id);
    assert!(next.cursor.is_none());
    let hits = recorder
        .find_traces(TraceQuery {
            name: Some("one".into()),
            errors: true,
            attributes: span_attributes!("phase" => "scan"),
            ..Default::default()
        })
        .await
        .unwrap();
    let spans = &hits.traces[0].spans;
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[1].parent_id.as_ref(), Some(&spans[0].id));
    assert!(spans[1].ended_ms >= spans[1].started_ms);
    let wire = serde_json::to_value(&spans[1]).unwrap();
    assert_eq!(wire["traceId"], spans[0].id);
    assert_eq!(wire["events"][0]["name"], "idle");
    assert!(wire["events"][0]["timeMs"].is_number());
    assert!(recorder
        .get_trace(&open.carrier().unwrap()["pi-memory-trace"])
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn filters_recorded_metrics_by_interval_and_typed_attributes() {
    let recorder = InMemoryTelemetryContext::new();
    let counter = MetricInstrument::new(
        recorder.metrics().unwrap(),
        MetricKind::Counter,
        "hits".into(),
        Default::default(),
    );
    for flag in [AttributeValue::from(true), AttributeValue::Int(1)] {
        counter.record(2.0, span_attributes!("flag" => flag), None);
    }
    let mut query = MetricQuery {
        name: "hits".into(),
        attributes: span_attributes!("flag" => true),
        ..Default::default()
    };
    let rows = recorder.find_metrics(query.clone()).await.unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0].count, rows[0].sum), (1, 2.0));
    query.start_min = Some(rows[0].interval_ms);
    query.start_max = query.start_min;
    assert_eq!(recorder.find_metrics(query).await.unwrap(), rows);
}

#[test]
fn renders_orphan_roots_children_events_and_escaped_control_characters() {
    let mut root: StoredSpan = serde_json::from_value(serde_json::json!({
        "id":"1", "traceId":"a", "parentId":"remote", "startedMs":1.0, "endedMs":2.8761,
        "name":"root\n", "attributes":{}, "events":[{"name":"event", "timeMs":0.5, "attributes":{}}],
        "links":[], "status":{"status":"ok"}
    })).unwrap();
    let mut child = root.clone();
    child.parent_id = Some("1".into());
    child.id = "2".into();
    child.events.clear();
    child.name = "child".into();
    root.links.push(StoredLink {
        trace_id: "r".into(),
        span_id: "s".into(),
        attributes: Default::default(),
    });
    assert_eq!(
        render_trace(&[child, root]),
        "root\\u000a (1.876ms)\n  · event (+0.5ms)\n  → link trace r span s\n  child (1.876ms)"
    );
}
