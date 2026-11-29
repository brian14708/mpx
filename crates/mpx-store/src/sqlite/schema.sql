CREATE TABLE IF NOT EXISTS conversations (
    scope BLOB PRIMARY KEY NOT NULL, owner TEXT NOT NULL, conversation TEXT NOT NULL,
    namespace TEXT NOT NULL, started INTEGER
) STRICT;
CREATE INDEX IF NOT EXISTS conversations_owner_started
    ON conversations(owner, started, conversation, namespace) WHERE started IS NOT NULL;

CREATE TABLE IF NOT EXISTS requests (
    key BLOB PRIMARY KEY NOT NULL,
    owner TEXT NOT NULL, id TEXT NOT NULL,
    scope BLOB REFERENCES conversations(scope) ON DELETE CASCADE,
    started INTEGER NOT NULL,
    observed INTEGER NOT NULL, duration_ns INTEGER NOT NULL,
    protocol TEXT, operation TEXT, model TEXT, status INTEGER, outcome TEXT NOT NULL,
    trace BLOB, service_tier TEXT, has_call INTEGER NOT NULL CHECK (has_call IN (0, 1)),
    input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
    cache_write_tokens INTEGER, reasoning_tokens INTEGER, cache_writes BLOB NOT NULL,
    digest BLOB NOT NULL, payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    CHECK (has_call = 0 OR scope IS NOT NULL)
) STRICT;
CREATE INDEX IF NOT EXISTS requests_owner_started ON requests(owner, started, id);
CREATE INDEX IF NOT EXISTS requests_scope_started ON requests(scope, started, id) WHERE scope IS NOT NULL;
CREATE INDEX IF NOT EXISTS requests_owner_trace_started
    ON requests(owner, trace, started, id) WHERE trace IS NOT NULL;
CREATE TABLE IF NOT EXISTS attempts (
    request_key BLOB NOT NULL REFERENCES requests(key) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (request_key, ordinal)
) WITHOUT ROWID, STRICT;
CREATE TABLE IF NOT EXISTS raw_exchanges (
    request_key BLOB NOT NULL REFERENCES requests(key) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= -1),
    request BLOB, request_complete INTEGER CHECK (request_complete IN (0, 1)),
    response BLOB, response_complete INTEGER CHECK (response_complete IN (0, 1)),
    PRIMARY KEY (request_key, ordinal),
    CONSTRAINT raw_request_capture CHECK (request IS NULL OR request_complete IS NOT NULL),
    CHECK (ordinal >= 0 OR request_complete IS NULL OR request IS NOT NULL),
    CHECK ((response IS NULL) = (response_complete IS NULL))
) STRICT;
CREATE TABLE IF NOT EXISTS calls (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, tip TEXT, payload BLOB NOT NULL,
    header BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    header_bytes INTEGER NOT NULL CHECK (header_bytes >= 0),
    PRIMARY KEY (scope, id)
) WITHOUT ROWID, STRICT;
CREATE INDEX IF NOT EXISTS calls_scope_tip ON calls(scope, tip);
CREATE TABLE IF NOT EXISTS nodes (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, parent TEXT, payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (scope, id)
) WITHOUT ROWID, STRICT;
CREATE INDEX IF NOT EXISTS nodes_scope_parent ON nodes(scope, parent);
CREATE TABLE IF NOT EXISTS gc (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, PRIMARY KEY (scope, id)
) WITHOUT ROWID, STRICT;
