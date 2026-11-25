//! Write deterministic starting cases for every fuzz target.

use std::{env, fs, io, path::PathBuf};

use mpx_fuzz::seeds::catalog;

fn main() -> io::Result<()> {
    let corpus = env::args_os().nth(1).map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("corpus"),
        PathBuf::from,
    );
    let seeds = catalog();
    for seed in &seeds {
        let directory = corpus.join(seed.target);
        fs::create_dir_all(&directory)?;
        fs::write(directory.join(format!("seed-{}", seed.name)), &seed.bytes)?;
    }
    println!("Wrote {} seeds to {}", seeds.len(), corpus.display());
    Ok(())
}
