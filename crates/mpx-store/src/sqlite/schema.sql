-- MPX SQLite schema. All times are Unix nanoseconds, durations are nanoseconds.
-- Documents are native SQLite JSONB. Use json(column) for ordinary JSON.
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    external_id TEXT NOT NULL,
    last_activity_ns INTEGER CHECK(last_activity_ns >= 0),
    metadata BLOB NOT NULL DEFAULT (jsonb('{}')) CHECK(json_valid(metadata,8)),
    UNIQUE(owner, external_id),
    UNIQUE(owner, id)
) STRICT;
CREATE INDEX conversations_by_activity ON conversations(owner,last_activity_ns,external_id)
    WHERE last_activity_ns IS NOT NULL;

CREATE TABLE blobs (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    sha256 BLOB NOT NULL CHECK(length(sha256)=32),
    compression TEXT NOT NULL CHECK(compression IN ('none','zstd')),
    original_size INTEGER NOT NULL CHECK(original_size BETWEEN 0 AND 67108864),
    data BLOB NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0 CHECK(pinned IN (0,1)),
    UNIQUE(owner,sha256),
    UNIQUE(owner,id),
    CHECK((compression='none' AND length(data)=original_size)
       OR (compression='zstd' AND length(data)<original_size))
) STRICT;

-- A log without raw bytes is the canonical document. Generated columns keep
-- its indexed dimensions in sync and preserve exact JSON numbers for usage.
CREATE TABLE requests (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    conversation_id INTEGER,
    external_id TEXT GENERATED ALWAYS AS (metadata ->> '$.request_id') STORED NOT NULL,
    bundle_sha256 BLOB NOT NULL CHECK(length(bundle_sha256)=32),
    trace_id BLOB CHECK(length(trace_id)=16),
    call_kind TEXT AS (metadata ->> '$.call_kind') STORED CHECK(call_kind IN ('turn','auxiliary','compaction')),
    diagnostic_count INTEGER AS (coalesce(json_array_length(metadata,'$.diagnostics'),0)) STORED,
    has_warnings INTEGER NOT NULL CHECK(has_warnings IN (0,1)),
    service_tier TEXT AS (metadata ->> '$.event.service_tier'),
    ttft_ns INTEGER AS (metadata ->> '$.event.time_to_first_token_ns') CHECK(ttft_ns >= 0),
    tpot_ns INTEGER AS (metadata ->> '$.event.time_per_output_token_ns') CHECK(tpot_ns >= 0),
    metadata BLOB NOT NULL CHECK(json_valid(metadata,8)),
    started_at_ns INTEGER AS (metadata ->> '$.event.started_at') STORED NOT NULL CHECK(started_at_ns >= 0),
    observed_at_ns INTEGER AS (metadata ->> '$.event.observed_at') STORED NOT NULL CHECK(observed_at_ns >= 0),
    duration_ns INTEGER AS (metadata ->> '$.event.duration_ns') STORED NOT NULL CHECK(duration_ns >= 0),
    provider TEXT AS (metadata ->> '$.event.provider') VIRTUAL,
    protocol TEXT AS (metadata ->> '$.event.protocol') STORED,
    operation TEXT AS (metadata ->> '$.event.operation') STORED,
    model TEXT AS (metadata ->> '$.event.model') STORED,
    http_status INTEGER AS (metadata ->> '$.event.http.status') STORED CHECK(http_status BETWEEN 100 AND 999),
    outcome TEXT AS (metadata ->> '$.event.outcome') STORED NOT NULL CHECK(outcome IN ('complete','error','interrupted')),
    usage BLOB AS (jsonb_extract(metadata,'$.event.usage')) STORED NOT NULL,
    cost BLOB AS (jsonb_extract(metadata,'$.event.cost')) STORED,
    captured INTEGER NOT NULL CHECK(captured IN (0,1)),
    request_blob_id INTEGER,
    response_blob_id INTEGER,
    request_complete INTEGER CHECK(request_complete IN (0,1)),
    response_complete INTEGER CHECK(response_complete IN (0,1)),
    CHECK((request_blob_id IS NULL) = (request_complete IS NULL)),
    CHECK((response_blob_id IS NULL) = (response_complete IS NULL)),
    CHECK(captured=1 OR (request_blob_id IS NULL AND response_blob_id IS NULL)),
    FOREIGN KEY(owner,request_blob_id) REFERENCES blobs(owner,id),
    FOREIGN KEY(owner,response_blob_id) REFERENCES blobs(owner,id),
    CHECK(owner IS (metadata ->> '$.owner')),
    UNIQUE(owner,external_id),
    UNIQUE(conversation_id,external_id,id),
    FOREIGN KEY(owner,conversation_id) REFERENCES conversations(owner,id) ON DELETE CASCADE
) STRICT;
CREATE INDEX requests_started ON requests(owner,started_at_ns,external_id);
CREATE INDEX requests_observed ON requests(owner,observed_at_ns,external_id);
CREATE INDEX requests_model ON requests(owner,model,started_at_ns,external_id) WHERE model IS NOT NULL;
CREATE INDEX requests_outcome ON requests(owner,outcome,started_at_ns,external_id);
CREATE INDEX requests_session ON requests(conversation_id,started_at_ns,external_id);
CREATE INDEX requests_trace ON requests(owner,trace_id,started_at_ns,external_id) WHERE trace_id IS NOT NULL;
CREATE INDEX requests_diagnostics ON requests(id) WHERE diagnostic_count > 0;
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    conversation_id INTEGER,
    request_id INTEGER NOT NULL REFERENCES requests(id) ON DELETE CASCADE,
    request_external_id TEXT NOT NULL,
    ordinal INTEGER AS (metadata ->> '$.ordinal') STORED NOT NULL CHECK(ordinal >= 0),
    metadata BLOB NOT NULL CHECK(json_valid(metadata,8)),
    started_at_ns INTEGER AS (metadata ->> '$.event.started_at') STORED NOT NULL CHECK(started_at_ns >= 0),
    observed_at_ns INTEGER AS (metadata ->> '$.event.observed_at') VIRTUAL NOT NULL CHECK(observed_at_ns >= 0),
    duration_ns INTEGER AS (metadata ->> '$.event.duration_ns') VIRTUAL NOT NULL CHECK(duration_ns >= 0),
    provider TEXT AS (metadata ->> '$.event.provider') VIRTUAL,
    protocol TEXT AS (metadata ->> '$.event.protocol') STORED,
    operation TEXT AS (metadata ->> '$.event.operation') VIRTUAL,
    model TEXT AS (metadata ->> '$.event.model') STORED,
    http_status INTEGER AS (metadata ->> '$.event.http.status') VIRTUAL CHECK(http_status BETWEEN 100 AND 999),
    outcome TEXT AS (metadata ->> '$.event.outcome') VIRTUAL NOT NULL CHECK(outcome IN ('complete','error','interrupted')),
    usage BLOB AS (jsonb_extract(metadata,'$.event.usage')) VIRTUAL NOT NULL,
    cost BLOB AS (jsonb_extract(metadata,'$.event.cost')) VIRTUAL,
    captured INTEGER NOT NULL CHECK(captured IN (0,1)),
    request_blob_id INTEGER,
    response_blob_id INTEGER,
    request_complete INTEGER CHECK(request_complete IN (0,1)),
    response_complete INTEGER CHECK(response_complete IN (0,1)),
    CHECK((request_blob_id IS NULL) = (request_complete IS NULL)),
    CHECK((response_blob_id IS NULL) = (response_complete IS NULL)),
    CHECK(captured=1 OR (request_blob_id IS NULL AND response_blob_id IS NULL)),
    FOREIGN KEY(owner,request_blob_id) REFERENCES blobs(owner,id),
    FOREIGN KEY(owner,response_blob_id) REFERENCES blobs(owner,id),
    UNIQUE(request_id,ordinal)
) STRICT;
CREATE INDEX attempts_dispatch ON attempts(conversation_id,started_at_ns,request_external_id,ordinal)
    WHERE request_complete=1;
CREATE TRIGGER attempt_parent BEFORE INSERT ON attempts
WHEN NOT EXISTS (SELECT 1 FROM requests WHERE id=NEW.request_id AND owner=NEW.owner
    AND external_id=NEW.request_external_id AND conversation_id IS NEW.conversation_id)
BEGIN
    SELECT RAISE(ABORT,'attempt parent mismatch');
END;

CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    conversation_id INTEGER NOT NULL,
    parent_id INTEGER,
    role TEXT NOT NULL,
    path_sha256 BLOB NOT NULL CHECK(length(path_sha256)=32),
    content_blob_id INTEGER NOT NULL,
    gc_pending INTEGER NOT NULL DEFAULT 0 CHECK(gc_pending IN (0,1)),
    UNIQUE(conversation_id,path_sha256),
    UNIQUE(conversation_id,id),
    FOREIGN KEY(owner,conversation_id) REFERENCES conversations(owner,id) ON DELETE CASCADE,
    FOREIGN KEY(conversation_id,parent_id) REFERENCES messages(conversation_id,id),
    FOREIGN KEY(owner,content_blob_id) REFERENCES blobs(owner,id)
) STRICT;
CREATE INDEX messages_parent ON messages(parent_id);
CREATE INDEX messages_pending ON messages(id) WHERE gc_pending=1;

CREATE TABLE calls (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    conversation_id INTEGER NOT NULL,
    request_id INTEGER UNIQUE,
    external_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK(sequence>=0),
    kind TEXT NOT NULL CHECK(kind IN ('turn','compaction','auxiliary')),
    agent TEXT,
    model TEXT,
    last_message_id INTEGER,
    message_count INTEGER NOT NULL CHECK(message_count>=0),
    tools_blob_id INTEGER,
    output_blob_id INTEGER NOT NULL,
    links BLOB NOT NULL CHECK(json_valid(links,8)),
    metadata BLOB NOT NULL CHECK(json_valid(metadata,8)),
    UNIQUE(conversation_id,external_id),
    CHECK((message_count=0)=(last_message_id IS NULL)),
    FOREIGN KEY(owner,conversation_id) REFERENCES conversations(owner,id) ON DELETE CASCADE,
    FOREIGN KEY(conversation_id,external_id,request_id) REFERENCES requests(conversation_id,external_id,id) ON DELETE CASCADE,
    FOREIGN KEY(conversation_id,last_message_id) REFERENCES messages(conversation_id,id),
    FOREIGN KEY(owner,tools_blob_id) REFERENCES blobs(owner,id),
    FOREIGN KEY(owner,output_blob_id) REFERENCES blobs(owner,id)
) STRICT;
CREATE INDEX calls_order ON calls(conversation_id,sequence,external_id);
CREATE INDEX calls_last ON calls(last_message_id);

CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    conversation_id INTEGER NOT NULL,
    external_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('observation','annotation','otlp_logs','otlp_traces')),
    timestamp_ns INTEGER CHECK(timestamp_ns>=0),
    duration_ns INTEGER CHECK(duration_ns>=0),
    agent TEXT,
    trace_id BLOB CHECK(length(trace_id)=16),
    span_id BLOB CHECK(length(span_id)=8),
    parent_span_id BLOB CHECK(length(parent_span_id)=8),
    trace_flags INTEGER CHECK(trace_flags BETWEEN 0 AND 255),
    metadata BLOB CHECK(metadata IS NULL OR json_valid(metadata,8)),
    payload_blob_id INTEGER,
    CHECK((trace_id IS NULL)=(trace_flags IS NULL)),
    CHECK((kind IN ('observation','annotation') AND payload_blob_id IS NULL
        AND timestamp_ns IS NOT NULL AND metadata IS NOT NULL)
       OR (kind IN ('otlp_logs','otlp_traces') AND payload_blob_id IS NOT NULL
        AND agent IS NOT NULL AND metadata IS NULL AND timestamp_ns IS NULL)),
    FOREIGN KEY(owner,conversation_id) REFERENCES conversations(owner,id) ON DELETE CASCADE,
    FOREIGN KEY(owner,payload_blob_id) REFERENCES blobs(owner,id)
) STRICT;
CREATE INDEX events_session ON events(conversation_id);
CREATE UNIQUE INDEX runtime_identity ON events(conversation_id,external_id) WHERE payload_blob_id IS NULL;
CREATE UNIQUE INDEX archive_identity ON events(conversation_id,external_id) WHERE payload_blob_id IS NOT NULL;
CREATE INDEX event_order ON events(conversation_id,timestamp_ns,external_id) WHERE payload_blob_id IS NULL;
CREATE INDEX event_trace ON events(trace_id) WHERE trace_id IS NOT NULL;

CREATE TABLE annotations (
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    target_type TEXT NOT NULL CHECK(target_type IN ('session','request','call','action')),
    target_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    updated_at_ns INTEGER NOT NULL CHECK(updated_at_ns>=0),
    data BLOB NOT NULL CHECK(json_valid(data,8) AND json_type(data)='object'),
    PRIMARY KEY(conversation_id,target_type,target_id,namespace)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER release_parent AFTER DELETE ON messages BEGIN
    UPDATE messages SET gc_pending=1 WHERE id=OLD.parent_id;
END;
CREATE TRIGGER release_tip AFTER DELETE ON calls BEGIN
    UPDATE messages SET gc_pending=1 WHERE id=OLD.last_message_id;
END;
CREATE INDEX requests_request_blob_id ON requests(request_blob_id) WHERE request_blob_id IS NOT NULL;
CREATE INDEX requests_response_blob_id ON requests(response_blob_id) WHERE response_blob_id IS NOT NULL;
CREATE INDEX attempts_request_blob_id ON attempts(request_blob_id) WHERE request_blob_id IS NOT NULL;
CREATE INDEX attempts_response_blob_id ON attempts(response_blob_id) WHERE response_blob_id IS NOT NULL;
CREATE INDEX calls_tools_blob_id ON calls(tools_blob_id) WHERE tools_blob_id IS NOT NULL;
CREATE INDEX calls_output_blob_id ON calls(output_blob_id) WHERE output_blob_id IS NOT NULL;
CREATE INDEX events_payload_blob_id ON events(payload_blob_id) WHERE payload_blob_id IS NOT NULL;
CREATE INDEX messages_content_blob_id ON messages(content_blob_id) WHERE content_blob_id IS NOT NULL;
CREATE VIEW blob_references AS
    SELECT request_blob_id AS blob_id FROM requests WHERE request_blob_id IS NOT NULL
    UNION ALL SELECT response_blob_id AS blob_id FROM requests WHERE response_blob_id IS NOT NULL
    UNION ALL SELECT request_blob_id AS blob_id FROM attempts WHERE request_blob_id IS NOT NULL
    UNION ALL SELECT response_blob_id AS blob_id FROM attempts WHERE response_blob_id IS NOT NULL
    UNION ALL SELECT tools_blob_id AS blob_id FROM calls WHERE tools_blob_id IS NOT NULL
    UNION ALL SELECT output_blob_id AS blob_id FROM calls WHERE output_blob_id IS NOT NULL
    UNION ALL SELECT payload_blob_id AS blob_id FROM events WHERE payload_blob_id IS NOT NULL
    UNION ALL SELECT content_blob_id AS blob_id FROM messages WHERE content_blob_id IS NOT NULL;

-- Indexed reachability check shared by statistics and offline maintenance.
CREATE VIEW unreferenced_blobs AS
    SELECT id FROM blobs WHERE pinned=0
    AND NOT EXISTS (SELECT 1 FROM blob_references WHERE blob_id=blobs.id);

CREATE VIEW blob_usage AS SELECT owner,compression,count(*) AS blob_count,
    sum(original_size) AS original_bytes,sum(length(data)) AS stored_bytes,
    sum(original_size-length(data)) AS saved_bytes FROM blobs GROUP BY owner,compression;
