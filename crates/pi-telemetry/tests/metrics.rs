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
