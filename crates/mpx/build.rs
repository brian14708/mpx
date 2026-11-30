//! Build and fingerprint the trace viewer assets.

use std::{fs, path::Path};

use sha2::{Digest, Sha256};

fn main() {
    println!("cargo:rerun-if-changed=styles.css");
    println!("cargo:rerun-if-changed=src/trace");
    let stylesheet = topcoat::tailwind::BuildConfig::new()
        .input("styles.css")
        .render()
        .expect("build the trace viewer stylesheet");
    emit_asset_url("MPX_STYLESHEET_URL", "tailwind.css", &stylesheet);
    let scripts = Path::new("src/trace/web");
    for (variable, filename) in [
        ("MPX_TIME_SCRIPT_URL", "time.js"),
        ("MPX_TRANSCRIPT_SCRIPT_URL", "transcript.js"),
    ] {
        emit_asset_url(variable, filename, &scripts.join(filename));
    }
}

fn emit_asset_url(variable: &str, filename: &str, source: &Path) {
    let bytes =
        fs::read(source).unwrap_or_else(|error| panic!("read {}: {error}", source.display()));
    let digest = Sha256::digest(bytes);
    let hash = u64::from_be_bytes(*digest.first_chunk().unwrap());
    let (name, extension) = filename.rsplit_once('.').expect("asset extension");
    println!("cargo:rustc-env={variable}=/assets/{name}-{hash:016x}.{extension}");
}
