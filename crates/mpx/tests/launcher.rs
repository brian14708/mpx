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
        "#!/bin/sh\ntrap 'exit 42' INT\n: > \"$MPX_TEST_READY\"\nfor i in 1 2 3 4 5 6 7 8 9 10; do sleep 1; done\n",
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
        .stdin(Stdio::null())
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
