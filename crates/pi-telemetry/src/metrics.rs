//! Counter, up/down counter and histogram instruments.
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{RequiredAttributeDefinition, SpanAttributes, TelemetryCarrier, TelemetryContext};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MetricKind {
    Counter,
    UpDownCounter,
    Histogram,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstrumentOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundaries: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricDefinition {
    pub kind: MetricKind,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundaries: Option<Vec<f64>>,
    pub attributes: BTreeMap<String, RequiredAttributeDefinition>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordedMeasurement {
    pub kind: MetricKind,
    pub name: String,
    #[serde(flatten)]
    pub options: InstrumentOptions,
    pub value: f64,
    pub attributes: SpanAttributes,
    pub context: Option<TelemetryCarrier>,
}

pub trait TelemetryMetrics: Send + Sync {
    fn record(&self, measurement: RecordedMeasurement);
}

#[derive(Clone)]
pub struct MetricInstrument {
    sink: Arc<dyn TelemetryMetrics>,
    kind: MetricKind,
    name: String,
    options: InstrumentOptions,
}

impl MetricInstrument {
    pub fn new(
        sink: Arc<dyn TelemetryMetrics>,
        kind: MetricKind,
        name: String,
        mut options: InstrumentOptions,
    ) -> Self {
        if kind != MetricKind::Histogram {
            options.boundaries = None;
        }
        Self {
            sink,
            kind,
            name,
            options,
        }
    }

    pub fn record(
        &self,
        value: f64,
        attributes: SpanAttributes,
        context: Option<Arc<dyn TelemetryContext>>,
    ) {
        let context = context.and_then(|ctx| ctx.carrier());
        self.sink.record(RecordedMeasurement {
            kind: self.kind,
            name: self.name.clone(),
            options: self.options.clone(),
            value,
            attributes,
            context,
        });
    }
}
