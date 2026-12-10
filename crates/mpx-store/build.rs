//! Create the local schema database used for compile-time query checking.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "sqlite")]
    build_sqlite_schema().expect("build the SQLite schema for SQLx");
}

#[cfg(feature = "sqlite")]
fn build_sqlite_schema() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, fs::File, path::PathBuf};

    use percent_encoding::{NON_ALPHANUMERIC, percent_encode};
    use sqlx::{Connection as _, SqliteConnection};

    println!("cargo::rerun-if-changed=src/sqlite/schema.sql");
    let path = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"))
        .join("sqlx-schema.sqlite3");
    let filename = percent_encode(path.as_os_str().as_encoded_bytes(), NON_ALPHANUMERIC);
    let database_url = format!("sqlite:{filename}");

    // Recreate the database so dropped and renamed schema objects disappear on rebuild.
    File::create(&path)?;
    tokio::runtime::Builder::new_current_thread()
        .build()?
        .block_on(async {
            let mut db = SqliteConnection::connect(&database_url).await?;
            sqlx::raw_sql(include_str!("src/sqlite/schema.sql"))
                .execute(&mut db)
                .await?;
            db.close().await
        })?;

    // Describe queries against this file even if the shell enables SQLx offline mode.
    println!("cargo::rustc-env=DATABASE_URL={database_url}?mode=ro");
    println!("cargo::rustc-env=SQLX_OFFLINE=false");
    Ok(())
}
