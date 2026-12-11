CREATE TABLE conversations (
    scope BLOB PRIMARY KEY NOT NULL, owner TEXT NOT NULL, conversation TEXT NOT NULL,
    started INTEGER, UNIQUE (owner, conversation)
) STRICT;
CREATE INDEX conversations_owner_started
    ON conversations(owner, started, conversation) WHERE started IS NOT NULL;

CREATE TABLE requests (
    key BLOB PRIMARY KEY NOT NULL,
    owner TEXT NOT NULL, id TEXT NOT NULL,
    scope BLOB REFERENCES conversations(scope) ON DELETE CASCADE,
    started INTEGER NOT NULL,
    observed INTEGER NOT NULL, duration_ns INTEGER NOT NULL,
    protocol TEXT, operation TEXT, model TEXT, status INTEGER, outcome TEXT NOT NULL,
    call_kind TEXT CHECK (call_kind IN ('turn', 'auxiliary', 'compaction')),
    trace BLOB, service_tier TEXT, has_call INTEGER NOT NULL CHECK (has_call IN (0, 1)),
    diagnostic_count INTEGER NOT NULL CHECK (diagnostic_count >= 0),
    input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
    cache_write_tokens INTEGER, reasoning_tokens INTEGER, cache_writes BLOB NOT NULL,
    cost_summary TEXT, ttft_ns INTEGER, tpot_ns INTEGER,
    bundle_digest BLOB NOT NULL, payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    CHECK (has_call = 0 OR scope IS NOT NULL)
) STRICT;
CREATE INDEX requests_owner_started ON requests(owner, started, id);
CREATE INDEX requests_owner_observed ON requests(owner, (observed < 0), observed, id);
CREATE INDEX requests_owner_model_started
    ON requests(owner, model, started, id) WHERE model IS NOT NULL;
CREATE INDEX requests_owner_outcome_started ON requests(owner, outcome, started, id);
CREATE INDEX requests_scope_started ON requests(scope, started, id);
CREATE INDEX requests_owner_trace_started
    ON requests(owner, trace, started, id) WHERE trace IS NOT NULL;
CREATE TABLE attempts (
    request_key BLOB NOT NULL REFERENCES requests(key) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (request_key, ordinal)
) WITHOUT ROWID, STRICT;
CREATE TABLE raw_exchanges (
    request_key BLOB NOT NULL REFERENCES requests(key) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= -1),
    request_frame BLOB, request_complete INTEGER CHECK (request_complete IN (0, 1)),
    response_frame BLOB, response_complete INTEGER CHECK (response_complete IN (0, 1)),
    PRIMARY KEY (request_key, ordinal),
    CONSTRAINT raw_request_capture CHECK (request_frame IS NULL OR request_complete IS NOT NULL),
    CHECK (ordinal >= 0 OR request_complete IS NULL OR request_frame IS NOT NULL),
    CHECK ((response_frame IS NULL) = (response_complete IS NULL))
) STRICT;
CREATE TABLE request_parts (
    id INTEGER PRIMARY KEY,
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    digest BLOB NOT NULL, payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    UNIQUE (scope, digest),
    UNIQUE (scope, id)
) STRICT;
CREATE TABLE calls (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, tip TEXT, payload BLOB NOT NULL,
    bytes INTEGER NOT NULL CHECK (bytes >= 0),
    tools_id INTEGER,
    PRIMARY KEY (scope, id),
    FOREIGN KEY (scope, tools_id) REFERENCES request_parts(scope, id)
) WITHOUT ROWID, STRICT;
CREATE INDEX calls_scope_tip ON calls(scope, tip);
CREATE INDEX calls_tools_id ON calls(tools_id) WHERE tools_id IS NOT NULL;
CREATE TRIGGER release_request_parts AFTER DELETE ON calls
WHEN OLD.tools_id IS NOT NULL
BEGIN
    DELETE FROM request_parts
    WHERE id = OLD.tools_id
      AND NOT EXISTS (SELECT 1 FROM calls WHERE tools_id = request_parts.id);
END;
CREATE VIEW transcript_calls AS
    SELECT a.*, t.payload AS tools_payload, t.bytes AS tools_bytes
    FROM calls a
    LEFT JOIN request_parts t ON t.scope = a.scope AND t.id = a.tools_id;
CREATE TABLE nodes (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, parent TEXT, payload BLOB NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (scope, id)
) WITHOUT ROWID, STRICT;
CREATE INDEX nodes_scope_parent ON nodes(scope, parent);
CREATE TABLE gc (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    id TEXT NOT NULL, PRIMARY KEY (scope, id)
) WITHOUT ROWID, STRICT;

CREATE TABLE blobs (
    digest BLOB PRIMARY KEY NOT NULL,
    media_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    filename TEXT,
    codec INTEGER NOT NULL CHECK (codec IN (0, 1)),
    payload BLOB NOT NULL
) WITHOUT ROWID, STRICT;

CREATE TABLE runtime_events (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    timestamp_ns INTEGER NOT NULL,
    call_id TEXT,
    action_id TEXT,
    kind TEXT NOT NULL,
    payload BLOB NOT NULL,
    bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (scope, event_id)
) WITHOUT ROWID, STRICT;
CREATE INDEX runtime_events_scope_order ON runtime_events(scope, sequence, event_id);
CREATE INDEX runtime_events_scope_call ON runtime_events(scope, call_id) WHERE call_id IS NOT NULL;
CREATE INDEX runtime_events_scope_action ON runtime_events(scope, action_id) WHERE action_id IS NOT NULL;

CREATE TABLE extensions (
    scope BLOB NOT NULL REFERENCES conversations(scope) ON DELETE CASCADE,
    target TEXT NOT NULL CHECK (target IN ('session', 'request', 'call', 'action')),
    target_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    payload BLOB NOT NULL,
    bytes INTEGER NOT NULL CHECK (bytes >= 0),
    PRIMARY KEY (scope, target, target_id, namespace)
) WITHOUT ROWID, STRICT;
CREATE INDEX extensions_scope_namespace ON extensions(scope, namespace);
