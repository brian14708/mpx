//! Write standalone MPX trace archives as a directory of Zstd-compressed Parquet tables.

use std::{fmt, fs::File, path::Path, sync::Arc};

use ::parquet::{
    basic::{Compression, Encoding, LogicalType, Repetition, Type as PhysicalType, ZstdLevel},
    data_type::{BoolType, ByteArray, ByteArrayType, Int64Type},
    errors::ParquetError,
    file::{
        metadata::KeyValue,
        properties::{EnabledStatistics, WriterProperties},
        writer::SerializedFileWriter,
    },
    schema::types::{ColumnPath, Type},
};
use serde::Serialize;

use crate::{
    AttemptLog, CallHeader, CallOutcome, CallTokens, CompactCall, ConversationKey, Error, Event,
    MessageNode, RawExchange, RequestLog, Result, SCHEMA_VERSION, StoredMessage,
};

const ROW_GROUP_BYTES: usize = 32 * 1024 * 1024;
const ROW_GROUP_ROWS: usize = 4096;

use Kind::{Binary, Boolean, Json, Text, Unsigned};

const SESSION_KEY: [Field; 2] = [required("owner", Text), required("session_id", Text)];

const REQUEST_KEY: [Field; 3] = [
    required("owner", Text),
    optional("session_id", Text),
    required("request_id", Text),
];

const REQUEST_FIELDS: [Field; 6] = [
    required("attempt_count", Unsigned),
    optional("final_upstream_provider", Text),
    optional("final_upstream_model", Text),
    optional("final_upstream_protocol", Text),
    optional("transcript_omission", Text),
    optional("diagnostics", Json),
];

const ATTEMPT_FIELDS: [Field; 2] = [
    required("attempt_index", Unsigned),
    optional("price_estimate", Json),
];

const EVENT_FIELDS: [Field; 23] = [
    required("started_at_ns", Unsigned),
    required("observed_at_ns", Unsigned),
    required("duration_ns", Unsigned),
    optional("time_to_first_token_ns", Unsigned),
    optional("time_per_output_token_ns", Unsigned),
    optional("protocol", Text),
    optional("operation", Text),
    optional("provider", Text),
    optional("model", Text),
    optional("response_model", Text),
    optional("http_status", Unsigned),
    required("outcome", Text),
    optional("input_tokens", Unsigned),
    optional("output_tokens", Unsigned),
    optional("cache_read_tokens", Unsigned),
    optional("cache_write_tokens", Unsigned),
    optional("reasoning_tokens", Unsigned),
    optional("cost_units", Unsigned),
    optional("cost_complete_attempts", Unsigned),
    optional("cost_partial_attempts", Unsigned),
    optional("cost_unavailable_attempts", Unsigned),
    optional("capture_omission", Text),
    required("event", Json),
];

const BODY_FIELDS: [Field; 5] = [
    required("capture_present", Boolean),
    optional("request_body", Binary),
    optional("request_complete", Boolean),
    optional("response_body", Binary),
    optional("response_complete", Boolean),
];

const CALL_FIELDS: [Field; 10] = [
    required("call_id", Text),
    required("sequence", Unsigned),
    optional("input_tip_id", Text),
    required("input_message_count", Unsigned),
    optional("previous_response_id", Text),
    optional("response_id", Text),
    optional("user_agent", Text),
    required("normalized_request", Json),
    required("normalized_outcome", Json),
    optional("normalized_tokens", Json),
];

const MESSAGE_FIELDS: [Field; 3] = [
    required("message_id", Text),
    optional("parent_message_id", Text),
    required("message", Json),
];

/// Streaming writer for a standalone MPX trace archive.
pub struct ArchiveWriter {
    requests: TableWriter,
    attempts: TableWriter,
    sessions: TableWriter,
    calls: TableWriter,
    messages: TableWriter,
}

impl fmt::Debug for ArchiveWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArchiveWriter").finish_non_exhaustive()
    }
}

impl ArchiveWriter {
    /// Start an archive in an existing directory. Each table file is created exclusively.
    /// # Errors
    /// Returns an error if a table file already exists or cannot be initialized.
    pub fn new(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        Ok(Self {
            requests: TableWriter::new(
                directory,
                "requests",
                REQUEST_KEY
                    .into_iter()
                    .chain(REQUEST_FIELDS)
                    .chain(EVENT_FIELDS)
                    .chain(BODY_FIELDS),
            )?,
            attempts: TableWriter::new(
                directory,
                "attempts",
                REQUEST_KEY
                    .into_iter()
                    .chain(ATTEMPT_FIELDS)
                    .chain(EVENT_FIELDS)
                    .chain(BODY_FIELDS),
            )?,
            sessions: TableWriter::new(
                directory,
                "sessions",
                SESSION_KEY
                    .into_iter()
                    .chain([optional("last_request_started_at_ns", Unsigned)]),
            )?,
            calls: TableWriter::new(
                directory,
                "calls",
                SESSION_KEY.into_iter().chain(CALL_FIELDS),
            )?,
            messages: TableWriter::new(
                directory,
                "messages",
                SESSION_KEY.into_iter().chain(MESSAGE_FIELDS),
            )?,
        })
    }

    /// Write a gateway request and its upstream attempts in dispatch order.
    /// # Errors
    /// Returns an error if an event or body cannot be written.
    pub fn write_request(&mut self, request: RequestLog, attempts: Vec<AttemptLog>) -> Result<()> {
        let key = || {
            [
                Cell::text(&request.owner),
                Cell::optional_text(
                    request
                        .conversation
                        .as_ref()
                        .map(|key| key.conversation.as_str()),
                ),
                Cell::text(&request.request_id),
            ]
        };
        let upstream = attempts.last().map(|attempt| &attempt.event);
        self.requests.write_row(
            key()
                .into_iter()
                .chain([
                    Cell::Unsigned(
                        u64::try_from(attempts.len()).map_err(|_| Error::Limit("attempt count"))?,
                    ),
                    Cell::optional_text(upstream.and_then(|event| event.provider.as_deref())),
                    Cell::optional_text(upstream.and_then(|event| event.model.as_deref())),
                    Cell::optional_text(upstream.and_then(|event| event.protocol.as_deref())),
                    Cell::optional_text(request.transcript_omission.as_deref()),
                    Cell::optional_json(
                        (!request.diagnostics.is_empty()).then_some(&request.diagnostics),
                    )?,
                ])
                .chain(event_cells(
                    &request.event,
                    request.raw_omission.as_deref(),
                )?)
                .chain(body_cells(request.raw)),
        )?;
        for attempt in attempts {
            self.attempts.write_row(
                key()
                    .into_iter()
                    .chain([
                        Cell::Unsigned(u64::from(attempt.ordinal)),
                        Cell::optional_json(attempt.estimate.as_ref())?,
                    ])
                    .chain(event_cells(
                        &attempt.event,
                        attempt.raw_omission.as_deref(),
                    )?)
                    .chain(body_cells(attempt.raw)),
            )?;
        }
        Ok(())
    }

    /// Write a session and its most recent request time, if available.
    /// # Errors
    /// Returns an error if the row cannot be written.
    pub fn write_session(
        &mut self,
        key: &ConversationKey,
        last_request_started_at_ns: Option<u64>,
    ) -> Result<()> {
        self.sessions.write_row([
            Cell::text(&key.owner),
            Cell::text(&key.conversation),
            Cell::number(last_request_started_at_ns),
        ])
    }

    /// Write a normalized call whose submitted input path is stored in the messages table.
    /// # Errors
    /// Returns an error if the row cannot be written.
    pub fn write_call(&mut self, key: &ConversationKey, call: &CompactCall) -> Result<()> {
        let record = &call.envelope;
        self.write_call_fields(
            key,
            &call.header,
            record.user_agent.as_deref(),
            serde_json::to_vec(&record.request)?,
            &record.outcome,
            record.tokens.as_ref(),
        )
    }

    pub(crate) fn write_call_fields(
        &mut self,
        key: &ConversationKey,
        header: &CallHeader,
        user_agent: Option<&str>,
        request_json: Vec<u8>,
        outcome: &CallOutcome,
        tokens: Option<&CallTokens>,
    ) -> Result<()> {
        self.calls.write_row([
            Cell::text(&key.owner),
            Cell::text(&key.conversation),
            Cell::text(&header.id),
            Cell::Unsigned(header.sequence),
            Cell::optional_text(header.tip.as_deref()),
            Cell::Unsigned(
                u64::try_from(header.length).map_err(|_| Error::Limit("call input messages"))?,
            ),
            Cell::optional_text(header.previous_response_id.as_deref()),
            Cell::optional_text(header.response_id.as_deref()),
            Cell::optional_text(user_agent),
            Cell::Bytes(request_json.into()),
            Cell::json(outcome)?,
            Cell::optional_json(tokens)?,
        ])
    }

    /// Write a normalized message and its position in a session's input history.
    /// # Errors
    /// Returns an error if the message cannot be decoded or written.
    pub fn write_message(&mut self, key: &ConversationKey, node: &MessageNode) -> Result<()> {
        let message = match &node.message {
            StoredMessage::Extended { mpx } => Cell::json(mpx)?,
            text @ StoredMessage::Text { .. } => Cell::json(&text.message()?)?,
        };
        self.messages.write_row([
            Cell::text(&key.owner),
            Cell::text(&key.conversation),
            Cell::text(&node.id),
            Cell::optional_text(node.parent.as_deref()),
            message,
        ])
    }

    /// Flush outstanding rows and finalize all table files.
    /// # Errors
    /// Returns an error if any table cannot be finalized.
    pub fn finish(self) -> Result<()> {
        for table in [
            self.requests,
            self.attempts,
            self.sessions,
            self.calls,
            self.messages,
        ] {
            table.finish()?;
        }
        Ok(())
    }
}

fn body_cells(raw: Option<RawExchange>) -> [Cell; BODY_FIELDS.len()] {
    let present = Cell::Boolean(raw.is_some());
    let raw = raw.unwrap_or_default();
    let [[request, request_complete], [response, response_complete]] = [raw.request, raw.response]
        .map(|body| {
            body.map_or([Cell::Null, Cell::Null], |body| {
                [Cell::Bytes(body.bytes.into()), Cell::Boolean(body.complete)]
            })
        });
    [
        present,
        request,
        request_complete,
        response,
        response_complete,
    ]
}

fn event_cells(
    event: &Event,
    capture_omission: Option<&str>,
) -> Result<[Cell; EVENT_FIELDS.len()]> {
    let usage = &event.usage;
    let cost = event.cost.as_ref();
    Ok([
        Cell::Unsigned(event.started_at),
        Cell::Unsigned(event.observed_at),
        Cell::Unsigned(event.duration_ns),
        Cell::number(event.time_to_first_token_ns),
        Cell::number(event.time_per_output_token_ns),
        Cell::optional_text(event.protocol.as_deref()),
        Cell::optional_text(event.operation.as_deref()),
        Cell::optional_text(event.provider.as_deref()),
        Cell::optional_text(event.model.as_deref()),
        Cell::optional_text(event.response_model.as_deref()),
        Cell::number(event.http.status.map(u64::from)),
        Cell::text(event.outcome.as_str()),
        Cell::number(usage.input_tokens),
        Cell::number(usage.output_tokens),
        Cell::number(usage.cached_input_tokens),
        Cell::number(usage.reported_cache_writes()),
        Cell::number(usage.reasoning_tokens),
        Cell::number(
            cost.and_then(|cost| cost.units)
                .and_then(|units| u64::try_from(units).ok()),
        ),
        Cell::number(cost.map(|cost| cost.complete)),
        Cell::number(cost.map(|cost| cost.partial)),
        Cell::number(cost.map(|cost| cost.unavailable)),
        Cell::optional_text(capture_omission),
        Cell::json(event)?,
    ])
}

impl From<ParquetError> for Error {
    fn from(error: ParquetError) -> Self {
        Self::Backend(Box::new(error))
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Unsigned,
    Boolean,
    Text,
    Binary,
    Json,
}

#[derive(Clone, Copy)]
struct Field {
    name: &'static str,
    kind: Kind,
    required: bool,
}

const fn required(name: &'static str, kind: Kind) -> Field {
    Field {
        name,
        kind,
        required: true,
    }
}

const fn optional(name: &'static str, kind: Kind) -> Field {
    Field {
        name,
        kind,
        required: false,
    }
}

impl Field {
    fn schema(self) -> ::parquet::errors::Result<Type> {
        let (physical, logical) = match self.kind {
            Unsigned => (PhysicalType::INT64, Some(LogicalType::integer(64, false))),
            Boolean => (PhysicalType::BOOLEAN, None),
            Text => (PhysicalType::BYTE_ARRAY, Some(LogicalType::String)),
            Binary => (PhysicalType::BYTE_ARRAY, None),
            Json => (PhysicalType::BYTE_ARRAY, Some(LogicalType::Json)),
        };
        Type::primitive_type_builder(self.name, physical)
            .with_repetition(if self.required {
                Repetition::REQUIRED
            } else {
                Repetition::OPTIONAL
            })
            .with_logical_type(logical)
            .build()
    }
}

enum Cell {
    Null,
    Unsigned(u64),
    Boolean(bool),
    Bytes(ByteArray),
}

impl Cell {
    fn number(value: Option<u64>) -> Self {
        value.map_or(Self::Null, Self::Unsigned)
    }

    fn optional_text(value: Option<&str>) -> Self {
        value.map_or(Self::Null, Self::text)
    }

    fn text(value: &str) -> Self {
        Self::Bytes(value.as_bytes().to_vec().into())
    }

    fn optional_json(value: Option<&impl Serialize>) -> Result<Self> {
        value.map_or(Ok(Self::Null), Self::json)
    }

    fn json(value: &impl Serialize) -> Result<Self> {
        Ok(Self::Bytes(serde_json::to_vec(value)?.into()))
    }
}

struct Column {
    field: Field,
    present: Vec<i16>,
    values: Values,
}

enum Values {
    Integer(Vec<i64>),
    Boolean(Vec<bool>),
    Bytes(Vec<ByteArray>),
}

impl Column {
    const fn new(field: Field) -> Self {
        let values = match field.kind {
            Unsigned => Values::Integer(Vec::new()),
            Boolean => Values::Boolean(Vec::new()),
            _ => Values::Bytes(Vec::new()),
        };
        Self {
            field,
            present: Vec::new(),
            values,
        }
    }

    fn push(&mut self, value: Cell) -> Result<usize> {
        if !self.field.required {
            self.present.push(i16::from(!matches!(value, Cell::Null)));
        }
        Ok(match (&mut self.values, value) {
            (_, Cell::Null) if !self.field.required => 1,
            (Values::Integer(values), Cell::Unsigned(value)) => {
                values.push(value.cast_signed());
                8
            }
            (Values::Boolean(values), Cell::Boolean(value)) => {
                values.push(value);
                1
            }
            (Values::Bytes(values), Cell::Bytes(bytes)) => {
                let size = bytes.len();
                values.push(bytes);
                size
            }
            _ => return Err(Error::Invalid("invalid Parquet archive column value")),
        })
    }
}

struct TableWriter {
    file: SerializedFileWriter<File>,
    columns: Vec<Column>,
    rows: usize,
    bytes: usize,
}

impl TableWriter {
    fn new(directory: &Path, name: &str, fields: impl IntoIterator<Item = Field>) -> Result<Self> {
        let mut schema = Vec::new();
        let mut columns = Vec::new();
        let mut props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
            .set_data_page_size_limit(4 * 1024 * 1024)
            .set_statistics_enabled(EnabledStatistics::None)
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "schema_version".to_owned(),
                SCHEMA_VERSION.to_string(),
            )]));
        for field in fields {
            schema.push(Arc::new(field.schema()?));
            if matches!(
                field.name,
                "owner"
                    | "session_id"
                    | "request_id"
                    | "attempt_index"
                    | "started_at_ns"
                    | "operation"
                    | "provider"
                    | "model"
                    | "final_upstream_model"
                    | "outcome"
            ) {
                props = props.set_column_statistics_enabled(
                    ColumnPath::from(field.name),
                    EnabledStatistics::Chunk,
                );
            }
            if matches!(field.kind, Binary | Json) {
                props = props.set_column_dictionary_enabled(ColumnPath::from(field.name), false);
            }
            if field.name == "request_body" {
                // Adjacent requests in a session often share a long prompt prefix.
                props = props
                    .set_column_encoding(ColumnPath::from(field.name), Encoding::DELTA_BYTE_ARRAY);
            }
            columns.push(Column::new(field));
        }
        let schema = Type::group_type_builder(name).with_fields(schema).build()?;
        let file = File::create_new(directory.join(format!("{name}.parquet")))?;
        let file = SerializedFileWriter::new(file, Arc::new(schema), Arc::new(props.build()))?;
        Ok(Self {
            file,
            columns,
            rows: 0,
            bytes: 0,
        })
    }

    fn write_row(&mut self, cells: impl IntoIterator<Item = Cell>) -> Result<()> {
        let mut cells = cells.into_iter();
        for column in &mut self.columns {
            let cell = cells
                .next()
                .ok_or(Error::Invalid("missing Parquet archive column"))?;
            self.bytes += column.push(cell)?;
        }
        if cells.next().is_some() {
            return Err(Error::Invalid("extra Parquet archive column"));
        }
        self.rows += 1;
        if self.rows >= ROW_GROUP_ROWS || self.bytes >= ROW_GROUP_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.rows == 0 {
            return Ok(());
        }
        let mut group = self.file.next_row_group()?;
        for column in &mut self.columns {
            let mut writer = group
                .next_column()?
                .ok_or(Error::Invalid("missing Parquet column"))?;
            let present = (!column.field.required).then_some(column.present.as_slice());
            match &mut column.values {
                Values::Integer(values) => {
                    writer
                        .typed::<Int64Type>()
                        .write_batch(values, present, None)?;
                    values.clear();
                }
                Values::Boolean(values) => {
                    writer
                        .typed::<BoolType>()
                        .write_batch(values, present, None)?;
                    values.clear();
                }
                Values::Bytes(values) => {
                    writer
                        .typed::<ByteArrayType>()
                        .write_batch(values, present, None)?;
                    values.clear();
                }
            }
            writer.close()?;
            column.present.clear();
        }
        group.close()?;
        self.rows = 0;
        self.bytes = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.flush()?;
        self.file.close()?;
        Ok(())
    }
}
