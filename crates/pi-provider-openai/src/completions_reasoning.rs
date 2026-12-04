//! Streamed reasoning metadata and its persisted Chat Completions replay formats.
use pi_core::AssistantMessage;
use serde_json::{json, Value};

pub(crate) const FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_text"];

fn valid_detail(detail: &Value) -> bool {
    let valid_optional = detail
        .get("id")
        .is_none_or(|v| v.is_null() || v.is_string())
        && detail.get("index").is_none_or(Value::is_number)
        && detail.get("format").is_none_or(Value::is_string);
    valid_optional
        && match detail["type"].as_str() {
            Some("reasoning.summary") => detail["summary"].is_string(),
            Some("reasoning.encrypted") => detail["data"].is_string(),
            Some("reasoning.text") => {
                detail["text"].is_string()
                    && detail
                        .get("signature")
                        .is_none_or(|v| v.is_null() || v.is_string())
            }
            _ => false,
        }
}

#[derive(Default)]
pub(crate) struct StreamedReasoning {
    pub field: Option<String>,
    pub opaque: Option<String>,
    details: Vec<Value>,
}

impl StreamedReasoning {
    /// OpenRouter sends multiple chunks per entry. A signature can arrive on
    /// its own after the last text delta.
    pub fn append_detail(&mut self, mut detail: Value) -> bool {
        if detail["type"] == "reasoning.text"
            && detail["text"].is_null()
            && detail["signature"].as_str().is_some_and(|s| !s.is_empty())
        {
            detail["text"] = json!("");
        }
        if !valid_detail(&detail) {
            return false;
        }
        let key = match detail["type"].as_str() {
            Some("reasoning.text") => Some("text"),
            Some("reasoning.summary") => Some("summary"),
            _ => None,
        };
        if let Some((key, last)) = key.zip(self.details.last_mut()) {
            if last["type"] == detail["type"]
                && (last["index"].is_null()
                    || detail["index"].is_null()
                    || last["index"] == detail["index"])
            {
                if let Value::String(text) = &mut last[key] {
                    text.push_str(detail[key].as_str().unwrap_or_default());
                }
                for field in ["id", "index", "format", "signature"] {
                    let missing = last[field].is_null()
                        || (matches!(field, "format" | "signature") && last[field] == "");
                    if missing {
                        if let Some(v) = detail.get(field) {
                            last[field] = v.clone();
                        }
                    }
                }
                return true;
            }
        }
        self.details.push(detail);
        true
    }

    pub fn signature(&self) -> Option<String> {
        if !self.details.is_empty() {
            return Some(json!(self.details).to_string());
        }
        if let Some(opaque) = &self.opaque {
            let mut encoded = json!({"reasoning_opaque":opaque});
            if let Some(field) = &self.field {
                encoded["field"] = json!(field);
            }
            return Some(encoded.to_string());
        }
        self.field.clone()
    }

    /// Read current thinking signatures and encrypted tool-call signatures
    /// written by older versions of the SDK.
    pub fn from_message(message: &AssistantMessage) -> Self {
        let mut replay = Self::default();
        let thinking = message
            .content
            .iter()
            .filter_map(|block| block.as_thinking());
        let mut first_text = true;
        for block in thinking {
            let signature = block.thinking_signature.as_deref().unwrap_or_default();
            if signature.starts_with('[') {
                if let Ok(details) = serde_json::from_str::<Vec<Value>>(signature) {
                    if !details.is_empty() && details.iter().all(valid_detail) {
                        replay.details = details;
                        return replay;
                    }
                }
            } else if signature.starts_with('{') {
                if let Ok(data) = serde_json::from_str::<Value>(signature) {
                    if let Some(opaque) =
                        data["reasoning_opaque"].as_str().filter(|v| !v.is_empty())
                    {
                        if data
                            .get("field")
                            .is_none_or(|v| v.as_str().is_some_and(|field| FIELDS.contains(&field)))
                        {
                            replay.opaque = Some(opaque.to_owned());
                            replay.field = data["field"].as_str().map(str::to_owned);
                        }
                    }
                }
            }
            if first_text && !block.thinking.trim().is_empty() {
                first_text = false;
                if replay.opaque.is_none() && FIELDS.contains(&signature) {
                    replay.field = Some(signature.to_owned());
                }
            }
        }
        for call in message.tool_calls() {
            let Some(signature) = call
                .thought_signature
                .as_deref()
                .filter(|s| s.starts_with('{'))
            else {
                continue;
            };
            if let Ok(detail) = serde_json::from_str::<Value>(signature) {
                if valid_detail(&detail)
                    && detail["type"] == "reasoning.encrypted"
                    && detail["data"].as_str().is_some_and(|v| !v.is_empty())
                    && detail["id"].as_str().is_some_and(|v| !v.is_empty())
                {
                    replay.details.push(detail);
                }
            }
        }
        replay
    }

    pub fn details(&self) -> &[Value] {
        &self.details
    }
}
