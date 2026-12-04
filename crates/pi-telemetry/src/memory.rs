//! In-memory recording adapter.
//!
//! Port of `.upstream/packages/telemetry/src/memory.ts`. Backend-neutral
//! reference implementation: sequential local ids and unbounded
//! process-local storage. Create a fresh instance per test or recording scope.

use crate::store::{
    MetricQuery, StoredEvent, StoredLink, StoredMetric, StoredSpan, StoredTrace, TelemetryStore,
    TracePage, TraceQuery,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::{
    Span, SpanAttributes, SpanOptions, SpanOutcome, SpanStatus, TelemetryContext, TelemetrySpan,
};
use crate::{SpanLink, TelemetryCarrier, TelemetryPropagation};

/// Detached snapshot of one recorded event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordedTelemetryEvent {
    pub name: String,
    #[serde(default)]
    pub attributes: SpanAttributes,
}

/// Detached snapshot of one recorded span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordedTelemetrySpan {
    pub id: u64,
    pub parent_id: Option<u64>,
    #[serde(default)]
    pub context: TelemetryCarrier,
    #[serde(default)]
    pub parent_context: Option<TelemetryCarrier>,
    #[serde(default)]
    pub links: Vec<SpanLink>,
    pub name: String,
    #[serde(default)]
    pub attributes: SpanAttributes,
    #[serde(default)]
    pub events: Vec<RecordedTelemetryEvent>,
    pub status: SpanStatus,
    pub settled: bool,
    /// Order in which spans settled, starting at 1. `None` while open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_sequence: Option<u64>,
}

#[derive(Debug)]
struct SpanRecord {
    started_us: u64,
    started: Instant,
    ended_ms: Option<f64>,
    event_times: Vec<f64>,
    snapshot: RecordedTelemetrySpan,
    explicit_status: bool,
}

#[derive(Debug, Default)]
struct State {
    spans: Vec<SpanRecord>,
    measurements: Vec<(u64, crate::RecordedMeasurement)>,
    scope: String,
    next_span_id: u64,
    next_end_sequence: u64,
}

impl State {
    fn new() -> Self {
        Self {
            spans: Vec::new(),
            measurements: Vec::new(),
            scope: uuid::Uuid::new_v4().to_string(),
            next_span_id: 1,
            next_end_sequence: 1,
        }
    }

    /// Span ids are handed out sequentially from 1 in push order, so the id
    /// doubles as the slot index.
    fn record_mut(&mut self, id: u64) -> Option<&mut SpanRecord> {
        self.spans
            .get_mut(usize::try_from(id).ok()?.checked_sub(1)?)
    }

    fn is_settled(&self, id: u64) -> bool {
        usize::try_from(id)
            .ok()
            .and_then(|index| index.checked_sub(1))
            .and_then(|index| self.spans.get(index))
            .is_some_and(|record| record.snapshot.settled)
    }

    fn create(&mut self, parent: Option<TelemetryCarrier>, options: SpanOptions) -> u64 {
        let id = self.next_span_id;
        self.next_span_id += 1;
        let parent_id = parent.as_ref().and_then(|p| {
            (p["pi-memory-scope"] == self.scope)
                .then(|| p["pi-memory-span"].parse().ok())
                .flatten()
        });
        let trace = parent
            .as_ref()
            .map(|p| p["pi-memory-trace"].clone())
            .unwrap_or_else(|| format!("{}:{id}", self.scope));
        let context = TelemetryCarrier::from([
            ("pi-memory-scope".into(), self.scope.clone()),
            ("pi-memory-span".into(), id.to_string()),
            ("pi-memory-trace".into(), trace),
        ]);
        self.spans.push(SpanRecord {
            started_us: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64,
            started: Instant::now(),
            ended_ms: None,
            event_times: Vec::new(),
            snapshot: RecordedTelemetrySpan {
                id,
                parent_id,
                context,
                parent_context: parent,
                links: options
                    .links
                    .into_iter()
                    .filter(|link| valid_carrier(&link.context))
                    .collect(),
                name: options.name,
                attributes: options.attributes,
                events: Vec::new(),
                status: SpanStatus::Ok,
                settled: false,
                end_sequence: None,
            },
            explicit_status: false,
        });
        id
    }

    fn settle(&mut self, id: u64, outcome: SpanOutcome) {
        let end_sequence = self.next_end_sequence;
        let Some(record) = self.record_mut(id) else {
            return;
        };
        if record.snapshot.settled {
            return;
        }
        if let SpanOutcome::Failure(error) = outcome {
            // An explicit status is never overwritten by the automatic one.
            if !record.explicit_status {
                record.snapshot.status = SpanStatus::Error { error };
            }
        }
        record.ended_ms =
            Some((record.started_us + record.started.elapsed().as_micros() as u64) as f64 / 1000.0);
        record.snapshot.settled = true;
        record.snapshot.end_sequence = Some(end_sequence);
        self.next_end_sequence += 1;
    }
}

/// Backend-neutral reference adapter that records spans in process memory.
///
/// Cloning shares the recording state, so one clone can be handed out as
/// `Arc<dyn TelemetryContext>` while another reads [`InMemoryTelemetryContext::spans`].
#[derive(Debug, Clone)]
pub struct InMemoryTelemetryContext {
    state: Arc<Mutex<State>>,
    parent: Option<TelemetryCarrier>,
}

impl InMemoryTelemetryContext {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State::new())),
            parent: None,
        }
    }

    /// Detached snapshots in span-start order, open spans included.
    pub fn spans(&self) -> Vec<RecordedTelemetrySpan> {
        self.state
            .lock()
            .spans
            .iter()
            .map(|record| record.snapshot.clone())
            .collect()
    }

    /// Detached measurements in recording order.
    pub fn measurements(&self) -> Vec<crate::RecordedMeasurement> {
        self.state
            .lock()
            .measurements
            .iter()
            .map(|(_, m)| m.clone())
            .collect()
    }

    /// This adapter as a shared context handle.
    pub fn as_context(&self) -> Arc<dyn TelemetryContext> {
        Arc::new(self.clone())
    }
}

impl Default for InMemoryTelemetryContext {
    fn default() -> Self {
        Self::new()
    }
}

fn valid_carrier(carrier: &TelemetryCarrier) -> bool {
    ["pi-memory-scope", "pi-memory-span", "pi-memory-trace"]
        .iter()
        .all(|key| carrier.contains_key(*key))
}

impl TelemetryPropagation for InMemoryTelemetryContext {
    fn inject(&self, context: &dyn TelemetryContext) -> Option<TelemetryCarrier> {
        context.carrier().filter(valid_carrier)
    }

    fn extract(&self, carrier: Option<TelemetryCarrier>) -> Arc<dyn TelemetryContext> {
        let parent = carrier.filter(valid_carrier).map(|mut c| {
            c.retain(|k, _| {
                matches!(
                    k.as_str(),
                    "pi-memory-scope" | "pi-memory-span" | "pi-memory-trace"
                )
            });
            c
        });
        Arc::new(Self {
            state: self.state.clone(),
            parent,
        })
    }
}

impl crate::TelemetryMetrics for InMemoryTelemetryContext {
    fn record(&self, measurement: crate::RecordedMeasurement) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let interval_ms = now.as_secs() / 10 * 10_000;
        self.state
            .lock()
            .measurements
            .push((interval_ms, measurement));
    }
}

impl TelemetryContext for InMemoryTelemetryContext {
    fn metrics(&self) -> Option<Arc<dyn crate::TelemetryMetrics>> {
        Some(Arc::new(self.clone()))
    }
    fn carrier(&self) -> Option<TelemetryCarrier> {
        self.parent.clone()
    }

    fn propagation(&self) -> Option<Arc<dyn TelemetryPropagation>> {
        Some(Arc::new(self.clone()))
    }

    fn start_span(&self, options: SpanOptions) -> Span {
        let id = self.state.lock().create(self.parent.clone(), options);
        Span::new(Arc::new(InMemorySpan {
            recorder: self.clone(),
            id,
        }))
    }
}

#[derive(Debug)]
struct InMemorySpan {
    recorder: InMemoryTelemetryContext,
    // Zero is an inert child of a settled span. It retains recorder capabilities.
    id: u64,
}

impl TelemetrySpan for InMemorySpan {
    fn metrics(&self) -> Option<Arc<dyn crate::TelemetryMetrics>> {
        self.recorder.metrics()
    }
    fn carrier(&self) -> Option<TelemetryCarrier> {
        self.recorder
            .state
            .lock()
            .record_mut(self.id)
            .map(|r| r.snapshot.context.clone())
    }

    fn propagation(&self) -> Option<Arc<dyn TelemetryPropagation>> {
        self.recorder.propagation()
    }

    fn start_span(&self, options: SpanOptions) -> Span {
        let mut state = self.recorder.state.lock();
        let id = if self.id == 0 || state.is_settled(self.id) {
            0
        } else {
            let context = state
                .record_mut(self.id)
                .map(|r| r.snapshot.context.clone());
            state.create(context, options)
        };
        Span::new(Arc::new(InMemorySpan {
            recorder: self.recorder.clone(),
            id,
        }))
    }

    fn add_link(&self, link: SpanLink) {
        if valid_carrier(&link.context) {
            if let Some(r) = self
                .recorder
                .state
                .lock()
                .record_mut(self.id)
                .filter(|r| !r.snapshot.settled)
            {
                r.snapshot.links.push(link);
            }
        }
    }
    fn add_event(&self, name: &str, attributes: SpanAttributes) {
        let mut state = self.recorder.state.lock();
        let Some(record) = state.record_mut(self.id) else {
            return;
        };
        if record.snapshot.settled {
            return;
        }
        record
            .event_times
            .push(record.started.elapsed().as_micros() as f64 / 1000.0);
        record.snapshot.events.push(RecordedTelemetryEvent {
            name: name.to_string(),
            attributes,
        });
    }

    fn set_attributes(&self, attributes: SpanAttributes) {
        let mut state = self.recorder.state.lock();
        let Some(record) = state.record_mut(self.id) else {
            return;
        };
        if record.snapshot.settled {
            return;
        }
        record.snapshot.attributes.extend(attributes);
    }

    fn set_status(&self, status: SpanStatus) {
        let mut state = self.recorder.state.lock();
        let Some(record) = state.record_mut(self.id) else {
            return;
        };
        if record.snapshot.settled {
            return;
        }
        record.snapshot.status = status;
        record.explicit_status = true;
    }

    fn end(&self, outcome: SpanOutcome) {
        self.recorder.state.lock().settle(self.id, outcome);
    }
}

fn carrier_id(c: &TelemetryCarrier) -> String {
    format!("{}:{}", c["pi-memory-scope"], c["pi-memory-span"])
}

impl SpanRecord {
    fn stored(&self) -> Option<StoredSpan> {
        let ended_ms = self.ended_ms?;
        let span = &self.snapshot;
        Some(StoredSpan {
            id: carrier_id(&span.context),
            trace_id: span.context["pi-memory-trace"].clone(),
            parent_id: span.parent_context.as_ref().map(carrier_id),
            name: span.name.clone(),
            started_ms: self.started_us as f64 / 1000.0,
            ended_ms,
            attributes: span.attributes.clone(),
            events: span
                .events
                .iter()
                .zip(&self.event_times)
                .map(|(e, t)| StoredEvent {
                    name: e.name.clone(),
                    time_ms: *t,
                    attributes: e.attributes.clone(),
                })
                .collect(),
            links: span
                .links
                .iter()
                .map(|link| StoredLink {
                    trace_id: link.context["pi-memory-trace"].clone(),
                    span_id: carrier_id(&link.context),
                    attributes: link.attributes.clone(),
                })
                .collect(),
            status: span.status.clone(),
        })
    }
}

fn matches_attributes(attrs: &SpanAttributes, filter: &SpanAttributes) -> bool {
    use crate::AttributeValue::{Float, Int};
    filter.iter().all(|(k, v)| {
        attrs.get(k).is_some_and(|actual| match (actual, v) {
            (Int(i), Float(f)) | (Float(f), Int(i)) => *i as f64 == *f,
            _ => actual == v,
        })
    })
}

fn trace(trace_id: String, mut spans: Vec<StoredSpan>) -> StoredTrace {
    spans.sort_by(|a, b| a.started_ms.total_cmp(&b.started_ms).then(a.id.cmp(&b.id)));
    StoredTrace { trace_id, spans }
}

#[async_trait::async_trait]
impl TelemetryStore for InMemoryTelemetryContext {
    async fn get_trace(
        &self,
        trace_id: &str,
    ) -> Result<Option<StoredTrace>, crate::TelemetryError> {
        let spans: Vec<_> = self
            .state
            .lock()
            .spans
            .iter()
            .filter(|r| r.snapshot.context["pi-memory-trace"] == trace_id)
            .filter_map(SpanRecord::stored)
            .collect();
        Ok((!spans.is_empty()).then(|| trace(trace_id.to_owned(), spans)))
    }

    async fn find_traces(&self, q: TraceQuery) -> Result<TracePage, crate::TelemetryError> {
        let limit = q.limit.unwrap_or(20);
        if limit == 0 {
            return Err(crate::TelemetryError::InvalidQuery {
                message: "limit must be positive".into(),
            });
        }
        // Microsecond integer keys avoid rounding a trace onto a neighboring page.
        let after: Option<(u64, String)> = q
            .cursor
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|_| crate::TelemetryError::InvalidQuery {
                message: "invalid trace cursor".into(),
            })?;
        let mut groups = BTreeMap::<String, Vec<StoredSpan>>::new();
        for span in self
            .state
            .lock()
            .spans
            .iter()
            .filter_map(SpanRecord::stored)
        {
            groups.entry(span.trace_id.clone()).or_default().push(span);
        }
        let mut traces: Vec<_> = groups
            .into_iter()
            .map(|(id, spans)| trace(id, spans))
            .filter(|t| {
                let first = &t.spans[0];
                let us = (first.started_ms * 1000.0).round() as u64;
                q.name.as_ref().is_none_or(|name| name == &first.name)
                    && q.start_min.is_none_or(|min| first.started_ms >= min)
                    && q.start_max.is_none_or(|max| first.started_ms <= max)
                    && after
                        .as_ref()
                        .is_none_or(|(at, id)| us < *at || (us == *at && t.trace_id > *id))
                    && (!q.errors || t.spans.iter().any(|s| s.status.is_error()))
                    && t.spans
                        .iter()
                        .any(|s| matches_attributes(&s.attributes, &q.attributes))
            })
            .collect();
        traces.sort_by(|a, b| {
            b.spans[0]
                .started_ms
                .total_cmp(&a.spans[0].started_ms)
                .then(a.trace_id.cmp(&b.trace_id))
        });
        let cursor = if traces.len() > limit {
            traces.truncate(limit);
            let last = &traces[limit - 1];
            Some(
                serde_json::json!([
                    (last.spans[0].started_ms * 1000.0).round() as u64,
                    last.trace_id
                ])
                .to_string(),
            )
        } else {
            None
        };
        Ok(TracePage { traces, cursor })
    }

    async fn find_metrics(
        &self,
        q: MetricQuery,
    ) -> Result<Vec<StoredMetric>, crate::TelemetryError> {
        Ok(self
            .state
            .lock()
            .measurements
            .iter()
            .filter(|(interval, m)| {
                m.name == q.name
                    && q.start_min.is_none_or(|min| *interval >= min)
                    && q.start_max.is_none_or(|max| *interval <= max)
                    && matches_attributes(&m.attributes, &q.attributes)
            })
            .map(|(interval, m)| StoredMetric {
                interval_ms: *interval,
                name: m.name.clone(),
                kind: m.kind,
                unit: m.options.unit.clone(),
                attributes: m.attributes.clone(),
                count: 1,
                sum: m.value,
                min: m.value,
                max: m.value,
            })
            .collect())
    }
}
