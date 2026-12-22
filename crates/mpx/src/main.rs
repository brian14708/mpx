//! Launch coding agents through a local MPX gateway and inspect their traces.

mod agent;
mod gateway;
mod models_dev;
mod otel;
mod provider;
mod trace;

use std::{
    ffi::OsString,
    fs, io,
    net::IpAddr,
    os::unix::fs::DirBuilderExt as _,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use mpx_tower::BoxError;
use tracing_subscriber::EnvFilter;

use crate::{agent::Agent, provider::ModelSelector};

const OWNER: &str = "local";

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Launch an agent and capture its API traffic.
    Run(Run),
    /// Manage the downloaded model pricing catalog.
    Pricing {
        #[command(subcommand)]
        action: PricingAction,
    },
    /// List, export, or browse saved traces.
    Trace {
        #[command(subcommand)]
        action: TraceAction,
    },
}

#[derive(Subcommand)]
enum PricingAction {
    /// Force-download the latest models.dev rates to the MPX state directory.
    Refresh,
}

#[derive(Args)]
struct Run {
    #[arg(value_enum)]
    agent: Agent,
    /// Route to an upstream model. Omit to capture native traffic.
    #[arg(long, value_name = "SELECTOR/MODEL", long_help = concat!(
        "Route to an upstream model. Omit to capture native traffic.\n\n",
        "Selectors: anthropic (Messages), openai (Responses), openai-chat (Chat Completions), ",
        "gemini (Interactions), gemini-content (GenerateContent)."
    ))]
    model: Option<ModelSelector>,
    /// Override the selected provider's upstream API base URL.
    #[arg(long, value_name = "URL")]
    upstream: Option<String>,
    /// Read the upstream API key from this environment variable.
    #[arg(long, value_name = "VARIABLE")]
    key_env: Option<String>,
    /// Leave the child agent's telemetry configuration untouched.
    #[arg(long)]
    no_otel: bool,
    /// Record to a specific trace database.
    #[arg(long, value_name = "FILE")]
    trace_db: Option<PathBuf>,
    /// Arguments passed to the agent after `--`.
    #[arg(last = true)]
    args: Vec<OsString>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum ExportFormat {
    /// ATIF v1.8 JSONL.
    V1,
    /// ATIF v2.0 (RFC 0004) consolidated trajectories NDJSON or .tar.zst archive.
    #[default]
    V2,
    /// ATIF v2.0 (RFC 0004) append-only events NDJSON (.atif-e.jsonl).
    V2Events,
    /// WARC 1.1 archive of captured gateway and upstream HTTP exchanges.
    Warc,
}

#[derive(Subcommand)]
enum TraceAction {
    /// List session IDs, most recently active first.
    List {
        /// SQLite file to inspect. Defaults to the shared trace database.
        path: Option<PathBuf>,
    },
    /// Export one session as ATIF (v2 by default) or WARC.
    Export {
        /// Session ID from `mpx trace list`.
        session_id: String,
        /// SQLite file to export. Defaults to the shared trace database.
        path: Option<PathBuf>,
        /// Export format.
        #[arg(short, long, value_enum, default_value_t = ExportFormat::V2)]
        format: ExportFormat,
        /// Output file (.tar.zst for v2, JSONL for v1/v2-events, .warc or .warc.gz for warc). Defaults to stdout. A .gz suffix compresses WARC output.
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },
    /// Browse saved traces in a local web viewer.
    Serve {
        /// SQLite file to inspect. Defaults to the shared trace database.
        #[arg(long)]
        path: Option<PathBuf>,
        /// IP address to bind. Use :: to listen on all IPv6 interfaces.
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        /// Port to bind. Defaults to an available port.
        #[arg(long, default_value_t = 0)]
        port: u16,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let action = Cli::parse().action;
    let default_log_level = match &action {
        Action::Pricing {
            action: PricingAction::Refresh,
        }
        | Action::Trace {
            action: TraceAction::Serve { .. },
        } => tracing::Level::INFO,
        _ => tracing::Level::WARN,
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(default_log_level.into())
                .from_env_lossy(),
        )
        .with_writer(io::stderr)
        .init();

    let result = match action {
        Action::Run(run) => agent::run(run).await,
        Action::Pricing {
            action: PricingAction::Refresh,
        } => models_dev::refresh().await.map(|()| ExitCode::SUCCESS),
        Action::Trace { action } => trace::inspect(action).await.map(|()| ExitCode::SUCCESS),
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("mpx: {error}");
            ExitCode::FAILURE
        }
    }
}

fn invalid(message: impl Into<String>) -> BoxError {
    io::Error::new(io::ErrorKind::InvalidInput, message.into()).into()
}

fn create_private_dir(directory: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(directory)
}

fn state_dir() -> Result<PathBuf, BoxError> {
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::home_dir().map(|home| home.join(".local/state")))
        .ok_or_else(|| invalid("could not find a local state directory"))?;
    Ok(state.join("mpx"))
}

#[test]
fn trace_commands() {
    use clap::CommandFactory as _;
    let cli = Cli::command();
    let trace = cli.find_subcommand("trace").unwrap();
    let commands = trace
        .get_subcommands()
        .map(clap::Command::get_name)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(commands, ["serve", "list", "export"].into());
}
