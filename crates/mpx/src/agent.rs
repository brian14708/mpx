use std::os::unix::{fs::PermissionsExt as _, net::UnixStream, process::ExitStatusExt as _};
use std::{
    env,
    ffi::OsString,
    fs, io,
    path::PathBuf,
    process::{ExitCode, ExitStatus},
    time::Duration,
};

use clap::ValueEnum;
use mpx_protocol::{BoxError, Protocol};
use mpx_store::{Recorder, RecorderConfig};
use nix::{
    sys::signal::{Signal, kill},
    unistd::Pid,
};
use signal_hook::{
    consts::SIGINT,
    iterator::{backend::SignalDelivery, exfiltrator::WithOrigin},
};
use tokio::{
    io::AsyncReadExt as _,
    net::{TcpListener, UnixStream as AsyncUnixStream},
    process::{Child, Command},
    signal::unix::{SignalKind, signal},
    sync::{oneshot, watch},
    task::JoinSet,
};
use uuid::Uuid;

use crate::{Run, gateway, invalid, pricing, provider::Target, trace};

const TOKEN_ENV: &str = "MPX_AGENT_TOKEN";
const CLAUDE_ENV: [(&str, &str); 5] = [
    ("ANTHROPIC_API_KEY", ""),
    ("CLAUDE_CODE_OAUTH_TOKEN", ""),
    ("CLAUDE_CODE_USE_BEDROCK", "0"),
    ("CLAUDE_CODE_USE_VERTEX", "0"),
    ("CLAUDE_CODE_USE_FOUNDRY", "0"),
];

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum Agent {
    Claude,
    Codex,
}

impl Agent {
    const fn executable(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }

    const fn protocol(self) -> Protocol {
        match self {
            Self::Claude => Protocol::Messages,
            Self::Codex => Protocol::Responses,
        }
    }

    fn command(
        self,
        executable: PathBuf,
        mut args: Vec<OsString>,
        url: &str,
        token: &str,
        key_env: &str,
        translated: bool,
    ) -> Result<(Command, Option<tempfile::NamedTempFile>), BoxError> {
        let mut command = Command::new(executable);
        command.env_remove(key_env).kill_on_drop(true);
        let settings = match self {
            Self::Claude => {
                let no_proxy = bypass_proxy();
                command
                    .envs(claude_gateway_env(url, token, translated))
                    .env("NO_PROXY", &no_proxy)
                    .env("no_proxy", &no_proxy);
                for (key, _) in CLAUDE_ENV {
                    command.env_remove(key);
                }
                Some(configure_claude(&mut args, url, token, translated)?)
            }
            Self::Codex => {
                configure_codex(&mut args, url, translated)?;
                command.env(TOKEN_ENV, token);
                None
            }
        };
        command.args(args);
        Ok((command, settings))
    }
}

fn claude_gateway_env<'a>(
    url: &'a str,
    token: &'a str,
    translated: bool,
) -> impl Iterator<Item = (&'static str, &'a str)> {
    [("ANTHROPIC_BASE_URL", url), ("ANTHROPIC_AUTH_TOKEN", token)]
        .into_iter()
        .chain(translated.then_some(("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY", "1")))
}

// Claude's settings can replace process env values. Apply the same gateway
// values at command-line settings precedence while retaining user flags.
fn configure_claude(
    args: &mut Vec<OsString>,
    url: &str,
    token: &str,
    translated: bool,
) -> Result<tempfile::NamedTempFile, BoxError> {
    let boundary = args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(args.len());
    let mut supplied = None;
    let mut index = 0;
    while index < boundary {
        let arg = &args[index];
        let spec = if arg == "--settings" {
            let value = args
                .get(index + 1)
                .filter(|value| *value != "--")
                .ok_or_else(|| invalid("Claude --settings requires a path or JSON object"))?;
            Some((value.clone(), 2))
        } else {
            arg.to_str()
                .and_then(|arg| arg.strip_prefix("--settings="))
                .map(|value| (OsString::from(value), 1))
        };
        if let Some((value, count)) = spec {
            if supplied.replace((value, index, count)).is_some() {
                return Err(invalid("use one Claude --settings value per launch"));
            }
            index += count;
        } else {
            index += 1;
        }
    }
    let mut settings = serde_json::Map::new();
    if let Some((value, position, count)) = supplied {
        let contents = if let Some(json) = value
            .to_str()
            .filter(|value| value.trim_start().starts_with('{'))
        {
            json.as_bytes().to_vec()
        } else {
            fs::read(value)
                .map_err(|error| invalid(format!("could not read Claude --settings: {error}")))?
        };
        settings = serde_json::from_slice(&contents)
            .map_err(|error| invalid(format!("invalid Claude --settings JSON: {error}")))?;
        args.drain(position..position + count);
    }
    let values = settings
        .entry("env")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .ok_or_else(|| invalid("Claude --settings env must be a JSON object"))?;
    for (name, value) in claude_gateway_env(url, token, translated).chain(CLAUDE_ENV) {
        if values.get(name).is_some_and(|current| current != value) {
            return Err(invalid(format!(
                "Claude --settings env.{name} conflicts with gateway routing"
            )));
        }
        values.insert(name.into(), value.into());
    }
    let mut file = tempfile::Builder::new()
        .prefix("mpx-claude-")
        .suffix(".json")
        .tempfile()?;
    serde_json::to_writer(file.as_file_mut(), &settings)?;
    let position = args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(args.len());
    args.splice(
        position..position,
        ["--settings".into(), file.path().into()],
    );
    Ok(file)
}

fn bypass_proxy() -> String {
    let existing = env::var("no_proxy")
        .or_else(|_| env::var("NO_PROXY"))
        .unwrap_or_default();
    if existing.is_empty() {
        "127.0.0.1".to_owned()
    } else {
        format!("{existing},127.0.0.1")
    }
}

pub(crate) async fn run(run: Run) -> Result<ExitCode, BoxError> {
    let executable = find_executable(run.agent.executable())?;
    let protocol = run.agent.protocol();
    let target = Target::resolve(protocol, run.model, run.upstream, run.key_env)?;
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    let token = Uuid::new_v4().to_string();
    let (mut command, _settings) = run.agent.command(
        executable,
        run.args,
        &url,
        &token,
        &target.key_env,
        target.model.is_some(),
    )?;
    let mut interrupt = Interrupt::new()?;
    let mut terminate = signal(SignalKind::terminate())?;
    let (path, database) = trace::create(run.trace_db)?;
    let recorder = Recorder::new(std::sync::Arc::new(database), RecorderConfig::default())?;
    let (pricing_updates, prices) = watch::channel(pricing::Pricing::default());
    let gateway = gateway::build(target, protocol, &token, recorder.clone(), prices)?;
    let (stop, stopped) = oneshot::channel();
    let mut server = tokio::spawn(gateway::serve(listener, gateway, stopped));
    tracing::info!(path = %path.display(), "recording trace");
    let mut pricing_tasks = JoinSet::new();
    let exit = match command.spawn() {
        Ok(mut child) => {
            pricing_tasks.spawn(async move {
                if let Err(error) = pricing::load(pricing_updates).await {
                    eprintln!("MPX pricing: {error}");
                }
            });
            tokio::select! {
                status = wait(&mut child, &mut interrupt, &mut terminate) => status.map_err(BoxError::from),
                result = &mut server => {
                    let _ = child.kill().await;
                    report(recorder.shutdown().await);
                    result??;
                    return Err(invalid("gateway stopped while the agent was running"));
                }
            }
        }
        Err(error) => Err(error.into()),
    };
    let _ = stop.send(());
    let server_result = server.await;
    let stats = recorder.shutdown().await;
    report(stats);
    if stats.committed == 0 && exit.as_ref().is_ok_and(ExitStatus::success) {
        tracing::warn!("no model API requests reached the gateway");
    }
    server_result??;
    Ok(exit_code(exit?))
}

fn report(stats: mpx_store::RecorderStats) {
    if stats.dropped > 0 || stats.failed > 0 {
        tracing::warn!(
            dropped = stats.dropped,
            failed = stats.failed,
            "trace recorder lost requests"
        );
    }
}

struct Interrupt {
    delivery: SignalDelivery<UnixStream, WithOrigin>,
    ready: AsyncUnixStream,
}

impl Interrupt {
    fn new() -> io::Result<Self> {
        let (read, write) = UnixStream::pair()?;
        read.set_nonblocking(true)?;
        write.set_nonblocking(true)?;
        let ready = AsyncUnixStream::from_std(read.try_clone()?)?;
        let delivery = SignalDelivery::with_pipe(read, write, WithOrigin::default(), [SIGINT])?;
        Ok(Self { delivery, ready })
    }

    async fn recv(&mut self) -> io::Result<()> {
        loop {
            let mut wakeup = [0_u8; 1];
            self.ready.read_exact(&mut wakeup).await?;
            // Keep the agent in the foreground group for terminal I/O. A terminal
            // interrupt reaches the agent directly, so don't forward it again.
            // User-origin group interrupts are indistinguishable from PID-directed ones.
            if self
                .delivery
                .pending()
                .any(|origin| origin.process.is_some())
            {
                return Ok(());
            }
        }
    }
}

async fn wait(
    child: &mut Child,
    interrupt: &mut Interrupt,
    terminate: &mut tokio::signal::unix::Signal,
) -> io::Result<ExitStatus> {
    let signal = tokio::select! {
        biased;
        status = child.wait() => return status,
        result = interrupt.recv() => {
            result?;
            Signal::SIGINT
        }
        _ = terminate.recv() => Signal::SIGTERM,
    };
    if let Some(pid) = child.id().and_then(|pid| i32::try_from(pid).ok()) {
        let _ = kill(Pid::from_raw(pid), signal);
    }
    if let Ok(status) = tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
        return status;
    }
    child.start_kill()?;
    child.wait().await
}

fn exit_code(status: ExitStatus) -> ExitCode {
    let code = status
        .code()
        .or_else(|| status.signal().map(|signal| 128 + signal));
    code.and_then(|code| u8::try_from(code).ok())
        .map_or(ExitCode::FAILURE, ExitCode::from)
}

fn find_executable(name: &str) -> Result<PathBuf, BoxError> {
    let path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|file| {
            file.metadata().is_ok_and(|metadata| {
                metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
            })
        })
        .ok_or_else(|| invalid(format!("could not find {name} on PATH")))
}

fn configure_codex(args: &mut Vec<OsString>, url: &str, translated: bool) -> Result<(), BoxError> {
    check_codex_overrides(args)?;
    let insertion = codex_scope(args);
    let mut provider = format!(
        r#"model_providers.mpx={{ name = "MPX", base_url = "{url}/v1", env_key = "{TOKEN_ENV}", wire_api = "responses", supports_websockets = false"#
    );
    if translated {
        provider.push_str(r#", capabilities = { remote_compaction = "unsupported" }"#);
    }
    provider.push_str(" }");
    let overrides = [
        OsString::from("-c"),
        OsString::from("model_provider=\"mpx\""),
        OsString::from("-c"),
        OsString::from(provider),
    ];
    args.splice(insertion..insertion, overrides);
    Ok(())
}

fn check_codex_overrides(args: &[OsString]) -> Result<(), BoxError> {
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let Some(arg) = arg.to_str() else { continue };
        let (option, value) = arg
            .split_once('=')
            .map_or((arg, None), |(key, value)| (key, Some(value)));
        match option {
            "--" => break,
            "--oss" | "--local-provider" | "--remote" => {
                return Err(invalid(format!(
                    "Codex option {option} conflicts with gateway routing"
                )));
            }
            "-c" | "--config" => {
                if let Some(config) = value.or_else(|| args.next().and_then(|value| value.to_str()))
                {
                    check_codex_config(config)?;
                }
            }
            _ if arg.starts_with("-c") && !arg.starts_with("--") => {
                check_codex_config(arg.trim_start_matches("-c"))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_codex_config(config: &str) -> Result<(), BoxError> {
    let key = config.split_once('=').map_or(config, |(key, _)| key).trim();
    let parsed = format!("{key} = true").parse::<toml_edit::DocumentMut>();
    let reserved = parsed.is_ok_and(|document| {
        ["model_provider", "model_providers", "openai_base_url"]
            .iter()
            .any(|key| document.contains_key(key))
    });
    if reserved {
        return Err(invalid(
            "Codex provider overrides conflict with gateway routing",
        ));
    }
    Ok(())
}

fn codex_scope(args: &[OsString]) -> usize {
    let Some(exec) = next_positional(args, 0)
        .filter(|&index| matches!(args[index].to_str(), Some("exec" | "e")))
    else {
        return 0;
    };
    next_positional(args, exec + 1)
        .filter(|&index| matches!(args[index].to_str(), Some("resume" | "fork" | "review")))
        .map_or(exec + 1, |index| index + 1)
}

fn next_positional(args: &[OsString], mut index: usize) -> Option<usize> {
    const VALUE_OPTIONS: &[&str] = &[
        "-c",
        "--config",
        "-m",
        "--model",
        "-p",
        "--profile",
        "-C",
        "--cd",
        "-i",
        "--image",
        "-s",
        "--sandbox",
        "-a",
        "--ask-for-approval",
        "--remote",
        "--remote-auth-token-env",
        "--enable",
        "--disable",
        "--local-provider",
        "--add-dir",
        "--thread-source",
        "--output-schema",
        "--color",
        "-o",
        "--output-last-message",
        "--cyber-access-program",
        "--search-query",
    ];
    while let Some(arg) = args.get(index) {
        let Some(arg) = arg.to_str() else {
            return Some(index);
        };
        if arg == "--" {
            return None;
        }
        if !arg.starts_with('-') || arg == "-" {
            return Some(index);
        }
        index += if VALUE_OPTIONS.contains(&arg) { 2 } else { 1 };
    }
    None
}
