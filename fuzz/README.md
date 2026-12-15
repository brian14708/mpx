# MPX fuzzing

The fuzz tests exercise protocol translation, streaming, graph resolution,
ATIF v1/v2 export, ATIF v2 import, consolidation, and truncation, catalog
parsing, and text redaction with varied inputs. Replay the generated seeds and
saved corpus to check for regressions or run a target with new inputs.

From the repository root, enter `nix develop` for the Rust nightly toolchain
and `cargo-fuzz`. The runner also requires Python 3.

| Task | Command |
| --- | --- |
| List targets | `cargo fuzz list` |
| Replay the generated seeds | `python3 scripts/fuzz.py --seeds-only` |
| Replay the saved corpus | `python3 scripts/fuzz.py` |
| Run the stream target for one minute | `python3 scripts/fuzz.py protocol_stream --seconds 60` |
| Reproduce a saved failure | `cargo fuzz run --sanitizer none TARGET fuzz/artifacts/TARGET/crash-HASH` |
