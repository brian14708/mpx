# Fuzzing

Use Python 3, cargo-fuzz, and the Rust toolchain listed in `rust-toolchain.toml`.
`nix develop` provides cargo-fuzz and the toolchain.

Run these commands from the repository root.

| Task | Command |
| --- | --- |
| List targets | `cargo fuzz list` |
| Replay all corpora | `python3 scripts/fuzz.py --jobs 4` |
| Replay repository seeds only | `python3 scripts/fuzz.py --seeds-only --jobs 4` |
| Fuzz every target for 60 seconds each | `python3 scripts/fuzz.py --seconds 60 --jobs 4` |
| Fuzz a single target | `python3 scripts/fuzz.py protocol_stream --seconds 60` |

To reproduce a crash, substitute the target name and saved artifact path.

```sh
cargo fuzz run -s none TARGET fuzz/artifacts/TARGET/crash-HASH
```
