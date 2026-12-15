use super::*;
impl From<sqlx::Error> for Error {
    fn from(error: sqlx::Error) -> Self {
        Self::Backend(Box::new(error))
    }
}

pub(super) fn connection_options() -> SqliteConnectOptions {
    SqliteConnectOptions::new()
        .busy_timeout(BUSY_TIMEOUT)
        .foreign_keys(true)
        // Keep read-ahead bounded while allowing the worker to overlap
        // row decoding with the next SQLite steps.
        .row_buffer_size(8)
}

pub(super) fn file_options(path: &Path) -> Result<SqliteConnectOptions> {
    source_options(path, false)
}

pub(super) fn source_options(path: &Path, immutable: bool) -> Result<SqliteConnectOptions> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.contains(&0) {
        return Err(Error::Invalid("SQLite path contains a NUL byte"));
    }
    // SQLite decodes URI escapes back into filename bytes. Escaping the whole
    // absolute path also keeps characters such as '?' and '#' literal.
    let mut uri = format!("file:{}", percent_encode(bytes, NON_ALPHANUMERIC));
    if immutable {
        // SQLx immutable(true) would URI-encode the already escaped filename again.
        uri.push_str("?immutable=1");
    }
    Ok(connection_options().filename(uri))
}

pub(super) fn reader_options(path: &Path, read_only: bool) -> Result<SqliteConnectOptions> {
    Ok(file_options(path)?
        .read_only(read_only)
        .pragma("query_only", "ON"))
}

pub(super) async fn open_readers(options: SqliteConnectOptions) -> Result<SqlitePool> {
    let pool = SqlitePoolOptions::new()
        .min_connections(2)
        .max_connections(8)
        .idle_timeout(None)
        .max_lifetime(None)
        .connect_with(options)
        .await?;
    let mut reader = pool.acquire().await?;
    check_schema(schema_version(&mut reader).await?)?;
    drop(reader);
    Ok(pool)
}

pub(super) async fn initialize(db: &mut Connection) -> Result<()> {
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    let version = schema_version(&mut tx).await?;
    if version == (0, 0)
        && sqlx::query_scalar!(
            r#"SELECT NOT EXISTS (SELECT 1 FROM sqlite_schema) AS "empty!: bool""#
        )
        .fetch_one(&mut *tx)
        .await?
    {
        sqlx::raw_sql(include_str!("schema.sql"))
            .execute(&mut *tx)
            .await?;
        sqlx::query("PRAGMA application_id=0x4D505800")
            .execute(&mut *tx)
            .await?;
        // PRAGMA assignments cannot take bound parameters.
        sqlx::query(AssertSqlSafe(format!(
            "PRAGMA user_version = {SCHEMA_VERSION}"
        )))
        .execute(&mut *tx)
        .await?;
    } else {
        check_schema(version)?;
    }
    tx.commit().await?;
    sqlx::query("PRAGMA optimize").execute(db).await?;
    Ok(())
}

pub(super) async fn schema_version(db: &mut Connection) -> Result<(i64, i64)> {
    let app = sqlx::query_scalar("PRAGMA application_id")
        .fetch_one(&mut *db)
        .await?;
    Ok((
        app,
        sqlx::query_scalar("PRAGMA user_version")
            .fetch_one(db)
            .await?,
    ))
}

pub(super) fn check_schema(version: (i64, i64)) -> Result<()> {
    if version != (0x4D50_5800, i64::from(SCHEMA_VERSION)) {
        return Err(Error::Invalid(
            "SQLite schema version mismatch, open a fresh database",
        ));
    }
    Ok(())
}

pub(super) async fn enable_wal(db: &mut Connection) -> Result<()> {
    let started = Instant::now();
    loop {
        // Concurrent first opens can hold a lock while SQLite changes journal mode.
        match sqlx::query_scalar::<_, String>("PRAGMA journal_mode = WAL")
            .fetch_one(&mut *db)
            .await
        {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(_) => return Err(Error::Invalid("SQLite could not enable WAL mode")),
            Err(error) if sqlite_busy(&error) && started.elapsed() < BUSY_TIMEOUT => {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn sqlite_busy(error: &sqlx::Error) -> bool {
    let code = error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::code);
    matches!(
        code.and_then(|code| code.parse::<i32>().ok())
            .map(|code| code & 0xff),
        Some(5 | 6)
    )
}
