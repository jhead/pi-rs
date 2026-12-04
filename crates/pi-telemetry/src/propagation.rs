//! Adapter-owned trace carriers and links that can be transferred across process boundaries.
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{SpanAttributes, TelemetryContext};

pub type TelemetryCarrier = BTreeMap<String, String>;

pub trait TelemetryPropagation: Send + Sync {
    fn inject(&self, context: &dyn TelemetryContext) -> Option<TelemetryCarrier>;
    fn extract(&self, carrier: Option<TelemetryCarrier>) -> Arc<dyn TelemetryContext>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpanLink {
    pub context: TelemetryCarrier,
    #[serde(default)]
    pub attributes: SpanAttributes,
}
