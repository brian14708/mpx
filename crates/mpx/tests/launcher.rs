//! Process-level regression tests for the MPX launcher.

#![cfg(unix)]

use std::{
    fs, io,
    os::unix::fs::PermissionsExt as _,
    process::Stdio,
    time::{Duration, Instant},
};

use nix::{
    sys::signal::{Signal, kill},
    unistd::Pid,
};

#[test]
fn pid_directed_interrupt_reaches_the_agent() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let state = directory.path().join("mpx");
    fs::create_dir(&state)?;
    fs::write(
        state.join("models.json"),
        r#"{
            "anthropic": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "openai": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "google": {"models": {"test": {"cost": {"input": 1, "output": 1}}}}
        }"#,
    )?;
    let agent = directory.path().join("codex");
    let ready = directory.path().join("ready");
    fs::write(
        &agent,
        "#!/bin/sh\ntrap 'exit 42' INT\n: > \"$MPX_TEST_READY\"\nread -r line\n",
    )?;
    fs::set_permissions(agent, fs::Permissions::from_mode(0o700))?;
    let inherited_path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(
        std::iter::once(directory.path().to_owned()).chain(std::env::split_paths(&inherited_path)),
    )?;
    let mut launcher = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_KEY"])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_READY", &ready)
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .stdin(Stdio::piped())
        .spawn()?;
    let result = (|| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready.exists() {
            if launcher.try_wait()?.is_some() || Instant::now() >= deadline {
                return Err(io::Error::other("test agent did not start").into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        kill(Pid::from_raw(i32::try_from(launcher.id())?), Signal::SIGINT)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = launcher.try_wait()? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err(io::Error::other("launcher did not shut down after SIGINT").into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    })();
    let status = match result {
        Ok(status) => status,
        Err(error) => {
            let _ = launcher.kill();
            let _ = launcher.wait();
            return Err(error);
        }
    };
    assert_eq!(status.code(), Some(42));
    Ok(())
}

fn setup_fake_agent(
    directory: &std::path::Path,
    name: &str,
    script: &str,
) -> Result<std::ffi::OsString, Box<dyn std::error::Error>> {
    let state = directory.join("mpx");
    fs::create_dir_all(&state)?;
    fs::write(
        state.join("models.json"),
        r#"{
            "anthropic": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "openai": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "google": {"models": {"test": {"cost": {"input": 1, "output": 1}}}}
        }"#,
    )?;
    let agent = directory.join(name);
    fs::write(&agent, script)?;
    fs::set_permissions(agent, fs::Permissions::from_mode(0o700))?;
    let inherited_path = std::env::var_os("PATH").unwrap_or_default();
    Ok(std::env::join_paths(
        std::iter::once(directory.to_owned()).chain(std::env::split_paths(&inherited_path)),
    )?)
}

#[test]
fn non_zero_child_exit_code_is_propagated() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 17\n")?;
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_KEY"])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .output()?;
    assert_eq!(output.status.code(), Some(17));
    Ok(())
}

#[test]
fn missing_api_key_and_invalid_agent_exit_with_error() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 0\n")?;

    let missing_key = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_UNSET_KEY"])
        .env_remove("MPX_TEST_UNSET_KEY")
        .env("XDG_STATE_HOME", directory.path())
        .env("PATH", &path)
        .output()?;
    assert!(!missing_key.status.success());
    let stderr = String::from_utf8_lossy(&missing_key.stderr);
    assert!(stderr.contains("MPX_TEST_UNSET_KEY"), "stderr: {stderr}");

    let invalid_agent = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "not-a-real-agent"])
        .output()?;
    assert!(!invalid_agent.status.success());
    Ok(())
}

#[test]
fn trace_and_pricing_subcommands_smoke_test() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 0\n")?;
    let trace_db = directory.path().join("smoke.sqlite3");

    let run = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args([
            "run",
            "codex",
            "--key-env",
            "MPX_TEST_KEY",
            "--trace-db",
            trace_db.to_str().unwrap(),
        ])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .output()?;
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(trace_db.is_file());

    let list = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["trace", "list", trace_db.to_str().unwrap()])
        .output()?;
    assert!(list.status.success());
    assert!(String::from_utf8_lossy(&list.stdout).contains("SESSION ID\tMODEL"));

    let requests = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["trace", "requests", trace_db.to_str().unwrap()])
        .output()?;
    assert!(requests.status.success());
    assert!(String::from_utf8_lossy(&requests.stdout).contains("SESSION ID\tREQUEST ID"));

    let pricing_help = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["pricing", "--help"])
        .output()?;
    assert!(pricing_help.status.success());
    assert!(String::from_utf8_lossy(&pricing_help.stdout).contains("refresh"));
    Ok(())
}
