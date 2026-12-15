//! ATIF v2.0 (RFC 0004) implementation: wire types, graph projection, stream consolidation,
//! inline truncation, and NDJSON / `.atif.tar.zst` I/O.

mod archive;
pub mod consolidate;
pub mod events;
pub mod io;
mod persistent;
pub mod project;
pub mod truncate;
pub mod wire;

pub use consolidate::{ConsolidateOptions, consolidate_events};
pub use events::{EventsOptions, project_call_record_events, project_session_events};
pub use io::{
    ArchiveContents, format_timestamp_ns, parse_timestamp_ns, read_archive_tar_zst,
    read_events_jsonl, read_events_jsonl_strict, read_trajectories_jsonl, write_archive_tar_zst,
    write_archive_tar_zst_with_resolver, write_events_jsonl, write_trajectories_jsonl,
};
pub use project::{MPX_EVIDENCE_NAMESPACE, ProjectOptions, SessionInput, project_sessions};
pub use truncate::{DEFAULT_INLINE_LIMIT_BYTES, OffloadedBlob, TruncationConfig, apply_truncation};
pub use wire::{
    Action, AgentMetadata, ApprovalInfo, AtifEventsDocument, AtifRecord, AtifTrajectoriesDocument,
    CanonicalAction, CanonicalExtension, CanonicalFileRead, CanonicalFileWrite,
    CanonicalMcpProvenance, CanonicalMultiAction, CanonicalShellCommand, CanonicalSubagent,
    CanonicalTaskStatus, Citation, CompactionInfo, ContentPart, DocumentManifest, DocumentMeta,
    DocumentType, EnvironmentDefinition, ErrorInfo, EventBranch, EventRecord, ExtensionPayload,
    ExtensionRecord, FinalMetrics, GranularTokenUsage, McpServerDefinition, MediaSource,
    ModelMetadata, OutputContentPart, Principal, ReasoningContent, SCHEMA_VERSION, SandboxInfo,
    Session, SessionPatch, SessionRecord, SkillDefinition, Step, StepMetrics, SubagentDefinition,
    ToolDefinition, Trajectory, TrajectoryEvent, TrajectoryPatch, TrajectoryRecord,
    TrajectoryWithSteps, TruncatedFields, TruncationInfo, TruncationStrategy, VcsInfo,
};
