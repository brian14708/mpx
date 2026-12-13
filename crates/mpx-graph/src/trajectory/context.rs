//! Cooperative harness, principal, and runtime environment metadata types.

use bon::Builder;
use mpx_protocol::{BlobReference, Extensions};
use serde::{Deserialize, Serialize};

use super::TruncatedFields;

/// Caller or actor identity for a session or trajectory.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Principal {
    /// Stable caller/actor identifier.
    #[builder(into)]
    pub identifier: Option<String>,
    /// Namespaced identity attributes.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Runtime sandbox configuration observed or supplied for an environment.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SandboxInfo {
    /// Sandbox implementation (for example `"docker"`, `"seatbelt"`, `"landlock"`).
    #[builder(into)]
    pub kind: Option<String>,
    /// Container or VM image reference.
    #[builder(into)]
    pub image: Option<String>,
    /// Whether outbound network access is restricted.
    pub network_restricted: Option<bool>,
    /// Whether filesystem access is restricted.
    pub filesystem_restricted: Option<bool>,
    /// Explicitly writable root paths.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub writable_roots: Vec<String>,
    /// Approval policy mode (for example `"on-request"`, `"never"`, `"auto-edit"`).
    #[builder(into)]
    pub approval_mode: Option<String>,
    /// Namespaced sandbox metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Version-control state of a workspace environment.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct VcsInfo {
    /// VCS name (for example `"git"` or `"jj"`).
    #[builder(into)]
    pub system: Option<String>,
    /// Repository remote URI.
    #[builder(into)]
    pub repo_uri: Option<String>,
    /// Repository root directory.
    #[builder(into)]
    pub root_dir: Option<String>,
    /// Active branch or bookmark name.
    #[builder(into)]
    pub branch: Option<String>,
    /// Checked-out commit or change ID.
    #[builder(into)]
    pub commit: Option<String>,
    /// Whether the working tree has uncommitted changes.
    pub dirty: Option<bool>,
    /// Optional content-addressed diff patch blob.
    pub diff: Option<BlobReference>,
    /// Namespaced VCS metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Runtime workspace or execution environment description.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct EnvironmentDefinition {
    /// Local key referenced by [`super::Action::environment_name`].
    #[builder(into)]
    pub name: Option<String>,
    /// Operating system name (for example `"linux"`, `"macos"`, `"windows"`).
    #[builder(into)]
    pub os: Option<String>,
    /// Operating system version.
    #[builder(into)]
    pub os_version: Option<String>,
    /// CPU architecture (for example `"x86_64"`, `"arm64"`).
    #[builder(into)]
    pub arch: Option<String>,
    /// Working directory path.
    #[builder(into)]
    pub cwd: Option<String>,
    /// Default shell path or name.
    #[builder(into)]
    pub shell: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Sandbox configuration.
    pub sandbox: Option<SandboxInfo>,
    /// Version-control metadata.
    pub vcs: Option<VcsInfo>,
    /// Namespaced environment extensions.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Discovered agent skill catalog entry.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SkillDefinition {
    /// Skill name.
    #[builder(into)]
    pub name: String,
    /// Human-readable description.
    #[builder(into)]
    pub description: Option<String>,
    /// Skill version string.
    #[builder(into)]
    pub version: Option<String>,
    /// Path or URI to the skill definition (for example `SKILL.md`).
    #[builder(into)]
    pub uri: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Optional archived skill bundle blob.
    pub source: Option<BlobReference>,
    /// Namespaced skill metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Configured MCP server catalog entry.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct McpServerDefinition {
    /// Local server name.
    #[builder(into)]
    pub name: String,
    /// Transport kind (for example `"stdio"`, `"sse"`, `"streamable_http"`, `"in_process"`).
    #[builder(into)]
    pub transport: Option<String>,
    /// Remote server URI, when applicable.
    #[builder(into)]
    pub uri: Option<String>,
    /// Executable command for stdio servers.
    #[builder(into)]
    pub command: Option<String>,
    /// Command arguments for stdio servers.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Server version string.
    #[builder(into)]
    pub version: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Tool names exposed by this server.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// Namespaced MCP server metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Configured subagent template catalog entry.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SubagentDefinition {
    /// Subagent template name.
    #[builder(into)]
    pub name: String,
    /// Human-readable description.
    #[builder(into)]
    pub description: Option<String>,
    /// Default model name for this subagent.
    #[builder(into)]
    pub model_name: Option<String>,
    /// System instructions (inline preview when truncated).
    #[builder(into)]
    pub system_instructions: Option<String>,
    /// Allowed tool names.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Local field-path truncation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "TruncatedFields::is_empty")]
    pub truncated_fields: TruncatedFields,
    /// Namespaced subagent metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Cooperative agent harness metadata.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct AgentMetadata {
    /// Agent or harness name (for example `"claude-code"`, `"codex-cli"`).
    #[builder(into)]
    pub name: String,
    /// Harness version string.
    #[builder(into)]
    pub version: Option<String>,
    /// Multi-agent role (for example `"coordinator"`, `"reviewer"`).
    #[builder(into)]
    pub role: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// System instructions (retains inline preview when truncated).
    #[builder(into)]
    pub system_instructions: Option<String>,
    /// Discovered skills available to this agent.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<SkillDefinition>,
    /// Configured MCP servers available to this agent.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServerDefinition>,
    /// Configured subagent templates available to this agent.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subagents: Vec<SubagentDefinition>,
    /// Local truncation metadata (for example truncated system instructions).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "TruncatedFields::is_empty")]
    pub truncated_fields: TruncatedFields,
    /// Namespaced harness metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}
