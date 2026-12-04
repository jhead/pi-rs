//! Plain-text rendering for traces returned by a telemetry store.
use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{SpanAttributes, SpanStatus, StoredSpan};

fn escaped(text: &str) -> String {
    let mut output = String::new();
    for ch in text.chars() {
        if ch.is_control() {
            write!(output, "\\u{:04x}", ch as u32).unwrap();
        } else {
            output.push(ch);
        }
    }
    output
}

fn attributes(values: &SpanAttributes) -> String {
    let mut output = String::new();
    for (key, value) in values {
        let json = serde_json::to_string(value).expect("telemetry attribute is serializable");
        write!(output, " {}={}", escaped(key), escaped(&json)).unwrap();
    }
    output
}

fn micros(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

/// Render a chronological forest. A missing remote parent becomes a local root.
pub fn render_trace(spans: &[StoredSpan]) -> String {
    let by_id: BTreeMap<_, _> = spans.iter().map(|span| (span.id.as_str(), span)).collect();
    let mut ordered: Vec<_> = by_id.values().copied().collect();
    ordered.sort_by(|a, b| a.started_ms.total_cmp(&b.started_ms));
    let mut children = BTreeMap::<&str, Vec<&StoredSpan>>::new();
    let mut roots = Vec::new();
    for span in ordered {
        match span
            .parent_id
            .as_deref()
            .filter(|id| by_id.contains_key(id))
        {
            Some(parent) => children.entry(parent).or_default().push(span),
            None => roots.push((span, 0)),
        }
    }
    let mut pending: Vec<_> = roots.into_iter().rev().collect();
    let mut lines = Vec::new();
    while let Some((span, depth)) = pending.pop() {
        let indent = "  ".repeat(depth);
        let mut line = format!(
            "{indent}{}{} ({}ms)",
            escaped(&span.name),
            attributes(&span.attributes),
            micros(span.ended_ms - span.started_ms)
        );
        if let SpanStatus::Error { error } = &span.status {
            line.push_str(" error");
            if let Some(error) = error {
                write!(
                    line,
                    " {}: {}",
                    escaped(&error.name),
                    escaped(&error.message)
                )
                .unwrap();
            }
        }
        lines.push(line);
        for event in &span.events {
            lines.push(format!(
                "{indent}  · {}{} (+{}ms)",
                escaped(&event.name),
                attributes(&event.attributes),
                micros(event.time_ms)
            ));
        }
        for link in &span.links {
            lines.push(format!(
                "{indent}  → link trace {} span {}{}",
                escaped(&link.trace_id),
                escaped(&link.span_id),
                attributes(&link.attributes)
            ));
        }
        if let Some(descendants) = children.get(span.id.as_str()) {
            pending.extend(descendants.iter().rev().map(|s| (*s, depth + 1)));
        }
    }
    lines.join("\n")
}
