//! The built-in tool set.
//!
//! Port of `.upstream/packages/agent/src/harness/tools/`, plus the `find` and
//! `grep` tools from `.upstream/packages/coding-agent/src/core/tools/`.

pub mod bash;
pub mod edit;
pub mod find;
pub mod grep;
pub mod image;
pub mod read;
pub mod write;

use std::sync::Arc;

use crate::error::ToolResultOf;
use crate::tool::AgentToolRef;
use crate::truncate::TruncationOptions;

/// Every built-in tool, in the order upstream registers them.
pub fn default_tools() -> Vec<AgentToolRef> {
    built_in_tools(bash::BashTool::new(), read::ReadTool::new())
}

/// Every built-in tool, with the same custom output limits for `read` and `bash`.
pub fn default_tools_with_output_limits(
    limits: TruncationOptions,
) -> ToolResultOf<Vec<AgentToolRef>> {
    Ok(built_in_tools(
        bash::BashTool::new().with_output_limits(limits)?,
        read::ReadTool::new().with_output_limits(limits)?,
    ))
}

fn built_in_tools(bash: bash::BashTool, read: read::ReadTool) -> Vec<AgentToolRef> {
    vec![
        Arc::new(bash),
        Arc::new(read),
        Arc::new(write::WriteTool::new()),
        Arc::new(edit::EditTool::new()),
        Arc::new(find::FindTool::new()),
        Arc::new(grep::GrepTool::new()),
    ]
}
