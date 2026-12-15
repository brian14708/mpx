use std::os::unix::{
    ffi::OsStrExt as _, fs::PermissionsExt as _, net::UnixStream, process::ExitStatusExt as _,
};
use std::{
    env,
    ffi::OsString,
    fs, io,
    path::PathBuf,
    process::{ExitCode, ExitStatus},
    time::Duration,
};

use clap::ValueEnum;
use mpx_model::Protocol;
use mpx_store::{Recorder, RecorderConfig};
use mpx_tower::BoxError;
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

use crate::{Run, gateway, invalid, models_dev, provider::Target, trace};

const TOKEN_ENV: &str = "MPX_AGENT_TOKEN";
const CLAUDE_GATEWAY_HINTS: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
const CLAUDE_ENV: [(&str, &str); 5] = [
    ("ANTHROPIC_API_KEY", ""),
    ("CLAUDE_CODE_OAUTH_TOKEN", ""),
    ("CLAUDE_CODE_USE_BEDROCK", "0"),
    ("CLAUDE_CODE_USE_VERTEX", "0"),
    ("CLAUDE_CODE_USE_FOUNDRY", "0"),
];

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum Agent {
    Agy,
    Claude,
    Codex,
}

impl Agent {
    const fn executable(self) -> &'static str {
        match self {
            Self::Agy => "agy",
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }

    const fn protocol(self) -> Protocol {
        match self {
            Self::Agy => Protocol::GenerateContent,
            Self::Claude => Protocol::Messages,
            Self::Codex => Protocol::Responses,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the command combines executable, telemetry, environment, and request configuration"
    )]
    fn command(
        self,
        executable: PathBuf,
        collector: Option<&crate::otel::Collector>,
        mut args: Vec<OsString>,
        url: &str,
        token: &str,
        key_env: &str,
        translated: bool,
    ) -> Result<(Command, Option<tempfile::NamedTempFile>), BoxError> {
        let mut command = Command::new(executable);
        command.env_remove(key_env).kill_on_drop(true);
        if matches!(self, Self::Agy | Self::Claude) {
            let no_proxy = bypass_proxy();
            command.env("NO_PROXY", &no_proxy).env("no_proxy", no_proxy);
        }
        if let Some(collector) = collector {
            collector.configure(self, &mut command, &mut args);
        }
        let settings = match self {
            Self::Agy => {
                command
                    .env("GOOGLE_GEMINI_BASE_URL", url)
                    .env("GEMINI_API_KEY", token)
                    .env_remove("GOOGLE_API_KEY");
                Some(configure_agy(&mut args)?)
            }
            Self::Claude => {
                command.envs(claude_gateway_env(url, token, translated));
                if env::var_os(CLAUDE_GATEWAY_HINTS).is_none() {
                    command.env(CLAUDE_GATEWAY_HINTS, "1");
                }
                for (key, _) in CLAUDE_ENV {
                    command.env_remove(key);
                }
                Some(configure_claude(
                    &mut args,
                    url,
                    token,
                    translated,
                    collector.map(|_| &command),
                )?)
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

fn take_settings(
    agent: Agent,
    args: &mut Vec<OsString>,
) -> Result<serde_json::Map<String, serde_json::Value>, BoxError> {
    let name = match agent {
        Agent::Agy => "Antigravity",
        Agent::Claude => "Claude",
        Agent::Codex => unreachable!("Codex does not use a settings file"),
    };
    let mut flags = args.iter().take_while(|arg| *arg != "--").enumerate();
    let mut supplied = None;
    while let Some((index, arg)) = flags.next() {
        let mut fields = arg.as_bytes().splitn(2, |byte| *byte == b'=');
        let flag = fields.next().unwrap_or_default();
        if flag != b"--settings" && !(matches!(agent, Agent::Agy) && flag == b"-settings") {
            continue;
        }
        let (value, end) = if let Some(value) = fields.next() {
            (std::ffi::OsStr::from_bytes(value), index + 1)
        } else {
            let (next, value) = flags.next().ok_or_else(|| {
                invalid(format!("{name} --settings requires a path or JSON object"))
            })?;
            (value.as_os_str(), next + 1)
        };
        if supplied.replace((value, index..end)).is_some() {
            return Err(invalid(format!(
                "use one {name} --settings value per launch"
            )));
        }
    }
    let Some((value, range)) = supplied else {
        return Ok(serde_json::Map::new());
    };
    let contents = if let Some(json) = value
        .to_str()
        .filter(|value| value.trim_start().starts_with('{'))
    {
        json.as_bytes().to_vec()
    } else {
        fs::read(value)
            .map_err(|error| invalid(format!("could not read {name} --settings: {error}")))?
    };
    let settings = serde_json::from_slice(&contents)
        .map_err(|error| invalid(format!("invalid {name} --settings JSON: {error}")))?;
    args.drain(range);
    Ok(settings)
}

fn configure_agy(args: &mut Vec<OsString>) -> Result<tempfile::NamedTempFile, BoxError> {
    let mut settings = take_settings(Agent::Agy, args)?;
    if settings
        .get("modelProvider")
        .is_some_and(|provider| provider != "gemini")
    {
        return Err(invalid(
            "Antigravity --settings modelProvider conflicts with gateway routing",
        ));
    }
    settings.insert("modelProvider".into(), "gemini".into());
    // Antigravity's root flags must precede any subcommand.
    insert_settings(args, 0, "mpx-agy-", &settings)
}

// Claude's settings can replace process env values. Apply the same gateway
// values at command-line settings precedence while retaining user flags.
fn configure_claude(
    args: &mut Vec<OsString>,
    url: &str,
    token: &str,
    translated: bool,
    otel: Option<&Command>,
) -> Result<tempfile::NamedTempFile, BoxError> {
    let mut settings = take_settings(Agent::Claude, args)?;
    let values = settings
        .entry("env")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .ok_or_else(|| invalid("Claude --settings env must be a JSON object"))?;
    if let Some(cmd) = otel {
        for (k, v) in cmd.as_std().get_envs() {
            let Some(k) = k.to_str() else { continue };
            if k.starts_with("OTEL_")
                || matches!(
                    k,
                    "CLAUDE_CODE_ENABLE_TELEMETRY"
                        | "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"
                        | "CLAUDE_CODE_PROPAGATE_TRACEPARENT"
                )
                || k.contains("BETA_TRACING")
            {
                values.insert(
                    k.into(),
                    v.and_then(|v| v.to_str()).unwrap_or_default().into(),
                );
            }
        }
    }
    for (name, value) in claude_gateway_env(url, token, translated).chain(CLAUDE_ENV) {
        if values.get(name).is_some_and(|current| current != value) {
            return Err(invalid(format!(
                "Claude --settings env.{name} conflicts with gateway routing"
            )));
        }
        values.insert(name.into(), value.into());
    }
    let position = args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(args.len());
    insert_settings(args, position, "mpx-claude-", &settings)
}

fn insert_settings(
    args: &mut Vec<OsString>,
    position: usize,
    prefix: &str,
    settings: &serde_json::Map<String, serde_json::Value>,
) -> Result<tempfile::NamedTempFile, BoxError> {
    let mut file = tempfile::Builder::new()
        .prefix(prefix)
        .suffix(".json")
        .tempfile()?;
    serde_json::to_writer(file.as_file_mut(), settings)?;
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
    bypass_proxy_with(&existing)
}

fn bypass_proxy_with(existing: &str) -> String {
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
    let session = Uuid::new_v4().to_string();
    let url = format!("http://{}/{session}", listener.local_addr()?);
    let token = Uuid::new_v4().to_string();
    let (path, database) = trace::create(run.trace_db).await?;
    let collector = if run.no_otel {
        None
    } else {
        crate::otel::Collector::start(run.agent, database.clone(), session.clone())
            .await
            .map_err(|err| tracing::warn!("OTLP unavailable: {err}"))
            .ok()
    };
    let (mut command, _settings) = run.agent.command(
        executable,
        collector.as_ref(),
        run.args,
        &url,
        &token,
        &target.key_env,
        target.model.is_some(),
    )?;
    let mut interrupt = Interrupt::new()?;
    let mut terminate = signal(SignalKind::terminate())?;

    let recorder = Recorder::new(database, RecorderConfig::default())?;
    let (catalog_updates, catalog) = watch::channel(mpx_catalog::Catalog::default());
    let (pricing_updates, prices) = watch::channel(mpx_catalog::Pricing::default());
    let refresh_catalog = models_dev::load(catalog_updates, pricing_updates)
        .await
        .inspect_err(|error| eprintln!("MPX models.dev: {error}"))
        .ok();
    let gateway = gateway::build(
        target,
        protocol,
        &token,
        session,
        recorder.clone(),
        catalog,
        prices,
        collector.as_ref().map(|c| c.scopes.clone()),
    )?;
    let (stop, stopped) = oneshot::channel();
    let mut server = tokio::spawn(gateway::serve(listener, gateway, stopped));
    tracing::info!(path = %path.display(), "recording trace");
    let mut catalog_tasks = JoinSet::new();
    let exit = match command.spawn() {
        Ok(mut child) => {
            if let Some(refresh) = refresh_catalog {
                catalog_tasks.spawn(refresh);
            }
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
    if let Some(c) = collector {
        c.finish().await;
    }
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

pub(crate) fn codex_scope(args: &[OsString]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antigravity_settings_precede_the_subcommand() {
        let mut args = [
            "agent",
            r#"-settings={"theme":"dark"}"#,
            "--",
            "--settings",
            "prompt",
        ]
        .map(OsString::from)
        .to_vec();
        let file = configure_agy(&mut args).unwrap();
        assert_eq!(args[0], "--settings");
        assert_eq!(args[1], file.path());
        assert_eq!(args[2..], ["agent", "--", "--settings", "prompt"]);
        let settings: serde_json::Value =
            serde_json::from_reader(fs::File::open(file.path()).unwrap()).unwrap();
        assert_eq!(
            settings,
            serde_json::json!({"modelProvider": "gemini", "theme": "dark"})
        );
    }

    #[test]
    fn antigravity_rejects_conflicting_provider_settings() {
        let mut args = ["--settings", r#"{"modelProvider":"other"}"#]
            .map(OsString::from)
            .to_vec();
        assert!(configure_agy(&mut args).is_err());
    }

    #[test]
    fn configure_codex_inserts_provider_overrides_in_scope() {
        let mut args = ["exec", "resume", "--model", "gpt-5", "session-1"]
            .map(OsString::from)
            .to_vec();
        configure_codex(&mut args, "http://127.0.0.1:9999/sess", true).unwrap();
        assert_eq!(args[0], "exec");
        assert_eq!(args[1], "resume");
        assert_eq!(args[2], "-c");
        assert_eq!(args[3], r#"model_provider="mpx""#);
        assert_eq!(args[4], "-c");
        let provider = args[5].to_str().unwrap();
        assert!(provider.contains(r#"base_url = "http://127.0.0.1:9999/sess/v1""#));
        assert!(provider.contains(r#"remote_compaction = "unsupported""#));
        assert_eq!(args[6..], ["--model", "gpt-5", "session-1"]);

        let mut plain = ["hello"].map(OsString::from).to_vec();
        configure_codex(&mut plain, "http://127.0.0.1:9999/sess", false).unwrap();
        assert_eq!(plain[0], "-c");
        assert!(!plain[3].to_str().unwrap().contains("remote_compaction"));
        assert_eq!(plain[4], "hello");
    }

    #[test]
    fn codex_override_and_config_checks_reject_provider_conflicts() {
        for conflicting in [
            vec!["--oss"],
            vec!["--local-provider=ollama"],
            vec!["--remote", "https://example.com"],
            vec!["-c", "model_provider=\"openai\""],
            vec!["--config=model_providers.mpx.base_url=\"https://example.com\""],
            vec!["-copenai_base_url=\"https://example.com\""],
        ] {
            let args: Vec<_> = conflicting.into_iter().map(OsString::from).collect();
            assert!(
                check_codex_overrides(&args).is_err(),
                "expected {args:?} to be rejected"
            );
        }

        // Safe overrides and arguments after `--` are accepted.
        let allowed = [
            "-c",
            "approval_policy=\"never\"",
            "--",
            "--oss",
            "-c",
            "model_provider=\"other\"",
        ]
        .map(OsString::from);
        check_codex_overrides(&allowed).unwrap();

        assert!(check_codex_config("model_provider = \"openai\"").is_err());
        assert!(check_codex_config("model_providers.custom.name = \"x\"").is_err());
        assert!(check_codex_config("openai_base_url = \"https://x\"").is_err());
        assert!(check_codex_config("sandbox_mode = \"read-only\"").is_ok());
    }

    #[test]
    fn codex_scope_locates_exec_and_nested_subcommands() {
        let to_args = |items: &[&str]| items.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(codex_scope(&to_args(&[])), 0);
        assert_eq!(codex_scope(&to_args(&["--model", "gpt-5", "prompt"])), 0);
        assert_eq!(codex_scope(&to_args(&["exec", "prompt"])), 1);
        assert_eq!(codex_scope(&to_args(&["-m", "gpt-5", "e", "prompt"])), 3);
        assert_eq!(codex_scope(&to_args(&["exec", "resume", "sess"])), 2);
        assert_eq!(
            codex_scope(&to_args(&[
                "-c", "k=v", "exec", "--color", "never", "review"
            ])),
            6
        );
        assert_eq!(codex_scope(&to_args(&["--", "exec", "resume"])), 0);
    }

    #[test]
    fn configure_claude_merges_settings_and_rejects_conflicts() {
        let mut args = [
            "--settings",
            r#"{"theme":"light","env":{"CUSTOM":"1"}}"#,
            "--",
            "prompt",
        ]
        .map(OsString::from)
        .to_vec();
        let file =
            configure_claude(&mut args, "http://127.0.0.1:8888/s", "tok", true, None).unwrap();
        assert_eq!(args[0], "--settings");
        assert_eq!(args[1], file.path());
        assert_eq!(args[2..], ["--", "prompt"]);
        let settings: serde_json::Value =
            serde_json::from_reader(fs::File::open(file.path()).unwrap()).unwrap();
        assert_eq!(settings["theme"], "light");
        assert_eq!(settings["env"]["CUSTOM"], "1");
        assert_eq!(
            settings["env"]["ANTHROPIC_BASE_URL"],
            "http://127.0.0.1:8888/s"
        );
        assert_eq!(settings["env"]["ANTHROPIC_AUTH_TOKEN"], "tok");
        assert_eq!(
            settings["env"]["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"],
            "1"
        );
        assert_eq!(settings["env"]["ANTHROPIC_API_KEY"], "");

        let mut conflicting = [
            "--settings",
            r#"{"env":{"ANTHROPIC_BASE_URL":"https://other"}}"#,
        ]
        .map(OsString::from)
        .to_vec();
        assert!(
            configure_claude(
                &mut conflicting,
                "http://127.0.0.1:8888/s",
                "tok",
                false,
                None
            )
            .is_err()
        );

        let mut non_object_env = ["--settings", r#"{"env":"bad"}"#]
            .map(OsString::from)
            .to_vec();
        assert!(
            configure_claude(
                &mut non_object_env,
                "http://127.0.0.1:8888/s",
                "tok",
                false,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn bypass_proxy_appends_loopback_address() {
        assert_eq!(bypass_proxy_with(""), "127.0.0.1");
        assert_eq!(
            bypass_proxy_with("localhost,.internal"),
            "localhost,.internal,127.0.0.1"
        );
        assert!(bypass_proxy().ends_with("127.0.0.1"));
    }
}
