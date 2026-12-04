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

/// Bind metric instruments to schema names, kinds, metadata and declared attributes.
pub struct TypedMetrics {
    sink: Arc<dyn TelemetryMetrics>,
    definitions: BTreeMap<String, MetricDefinition>,
}

impl TypedMetrics {
    pub fn new(
        sink: Arc<dyn TelemetryMetrics>,
        schemas: Vec<crate::TelemetrySchema>,
    ) -> Result<Self, crate::TelemetryError> {
        let mut definitions = BTreeMap::new();
        for schema in schemas {
            schema.validate()?;
            for (name, definition) in schema.metrics {
                if definitions.insert(name.clone(), definition).is_some() {
                    return Err(crate::TelemetryError::InvalidSchema {
                        message: format!("duplicate metric {name}"),
                    });
                }
            }
        }
        Ok(Self { sink, definitions })
    }

    pub fn instrument(
        &self,
        name: &str,
        kind: MetricKind,
    ) -> Result<TypedMetricInstrument, crate::TelemetryError> {
        let definition = self
            .definitions
            .get(name)
            .filter(|def| def.kind == kind)
            .ok_or_else(|| crate::TelemetryError::InvalidSchema {
                message: format!("unknown {kind:?} instrument {name}"),
            })?;
        let instrument = MetricInstrument::new(
            self.sink.clone(),
            kind,
            name.to_string(),
            InstrumentOptions {
                description: Some(definition.description.clone()),
                unit: definition.unit.clone(),
                boundaries: definition.boundaries.clone(),
            },
        );
        Ok(TypedMetricInstrument {
            instrument,
            attributes: definition.attributes.clone(),
        })
    }
}

pub struct TypedMetricInstrument {
    instrument: MetricInstrument,
    attributes: BTreeMap<String, RequiredAttributeDefinition>,
}

impl TypedMetricInstrument {
    pub fn record(
        &self,
        value: f64,
        attributes: SpanAttributes,
        context: Option<Arc<dyn TelemetryContext>>,
    ) -> Result<(), crate::TelemetryError> {
        crate::schema::check_required_attributes(
            &self.instrument.name,
            &crate::AttributeScope::Measurement,
            &self.attributes,
            &attributes,
        )?;
        self.instrument.record(value, attributes, context);
        Ok(())
    }
}
