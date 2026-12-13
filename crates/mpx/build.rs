//! Build and fingerprint the trace viewer assets.

use std::{env, fs, path::Path};

use sha2::{Digest, Sha256};

fn main() {
    println!("cargo:rerun-if-changed=styles.css");
    println!("cargo:rerun-if-changed=src/trace");
    println!("cargo:rerun-if-env-changed=MPX_TAILWINDCSS");
    let tailwind = topcoat::tailwind::BuildConfig::new().input("styles.css");
    let tailwind = if let Some(executable) = env::var_os("MPX_TAILWINDCSS") {
        tailwind.executable(executable)
    } else {
        tailwind
    };
    let stylesheet = tailwind
        .render()
        .expect("build the trace viewer stylesheet");
    emit_asset_url("MPX_STYLESHEET_URL", "tailwind.css", &stylesheet);
    let assets = Path::new("src/trace/web");
    for (variable, filename) in [
        ("MPX_FAVICON_URL", "favicon.svg"),
        ("MPX_TIME_SCRIPT_URL", "time.js"),
        ("MPX_EXPLORER_SCRIPT_URL", "explorer.js"),
    ] {
        emit_asset_url(variable, filename, &assets.join(filename));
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
