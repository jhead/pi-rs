use pi_telemetry::*;

#[test]
fn histogram_measurements_include_options_and_the_observed_trace() {
    let recorder = InMemoryTelemetryContext::new();
    let span = recorder.start_span("request".into());
    let metric = MetricInstrument::new(
        span.metrics().unwrap(),
        MetricKind::Histogram,
        "latency".into(),
        InstrumentOptions {
            unit: Some("ms".into()),
            boundaries: Some(vec![1.0, 5.0]),
            ..Default::default()
        },
    );
    metric.record(2.0, Default::default(), Some(span.as_context()));
    let measurement = &recorder.measurements()[0];
    assert_eq!(measurement.context, span.carrier());
    let wire = serde_json::to_value(measurement).unwrap();
    assert_eq!(wire["kind"], "histogram");
    assert_eq!(wire["unit"], "ms");
    assert_eq!(wire["boundaries"], serde_json::json!([1.0, 5.0]));
    assert_eq!(wire["value"], 2.0);
}

#[test]
fn typed_metrics_enforce_the_schema_and_install_its_metadata() {
    let schema = TelemetrySchema::from_json(r#"{"version":1,"spans":{},"metrics":{"latency":{"kind":"histogram","description":"Elapsed","unit":"ms","boundaries":[1,5],"attributes":{"cached":{"type":"boolean","description":"Hit","required":true}}}}}"#).unwrap();
    let recorder = InMemoryTelemetryContext::new();
    let typed = pi_telemetry::metrics::TypedMetrics::new(recorder.metrics().unwrap(), vec![schema])
        .unwrap();
    assert!(typed.instrument("latency", MetricKind::Counter).is_err());
    let histogram = typed.instrument("latency", MetricKind::Histogram).unwrap();
    assert!(histogram.record(3.0, Default::default(), None).is_err());
    assert!(histogram
        .record(3.0, span_attributes!("cached" => 1_i64), None)
        .is_err());
    histogram
        .record(3.0, span_attributes!("cached" => false), None)
        .unwrap();
    let measurement = &recorder.measurements()[0];
    assert_eq!(measurement.options.unit.as_deref(), Some("ms"));
    assert_eq!(measurement.options.boundaries, Some(vec![1.0, 5.0]));
}
