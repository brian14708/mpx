use std::{
    borrow::Cow,
    collections::BTreeMap,
    fmt,
    future::Future,
    pin::Pin,
    str::FromStr,
    sync::Arc,
    task::{Context, Poll},
};

use futures_util::StreamExt;
use mpx_protocol::{
    ApiError, ApiErrorKind, BlockDelta, ContentBlock, EnumToken, Error, EventStream, Extensions,
    ModelRequest, ModelResponseBody, prompt_cache::PromptBoundary, RequestContext, StreamEvent, Tool,
    ToolArguments, ToolChoice, prelude::*,
};
use serde_json::Value;
use tower_layer::Layer;
use tower_service::Service;

use mpx_redact::{
    Error as RedactionError, JsonRestorer, Redactor, Replacement, ReplacementMap, Restorer, Rules,
};

use crate::{BoxError, ModelService, ServiceError, transport::is_passthrough_request};

const DEFAULT_HMAC_KEY: &str = "mpx-redact-static-key-v1";

/// Masks visible request text and restores echoed replacements in responses.
///
/// Place this layer after ingress and before upstream encoding. It covers visible text,
/// structured tool arguments and declarations, metadata, provider extension values,
/// and nested tool results. Generated aliases and markers
/// use a versioned HMAC-SHA-256 derivation with the request session ID as scope. Raw passthrough
/// routes are rejected. The client must be trusted to receive the restored values,
/// since the upstream can echo any replacement it received.
/// Streamed text beginning with a JSON object or array and JSON tool arguments
/// are restored incrementally with JSON string escaping and unchanged object keys.
///
/// Call [`RedactionLayer::with_replacement_map`] to attach the issued
/// [`mpx_redact::ReplacementMap`] to each response's Rust extensions.
///
/// ```
/// use mpx_protocol::Translator;
/// use mpx_redact::{Matcher, Replacement, Rules};
/// use mpx_tower::{IngressLayer, RedactionLayer};
/// use tower::ServiceBuilder;
///
/// let translator = Translator::default();
/// let rule = (
///     Matcher::regex(r"\bID-[0-9]+\b")?,
///     Replacement::marker("SECRET")?,
/// );
/// let rules = Rules::new([rule]);
/// let layers = ServiceBuilder::new()
///     .layer(IngressLayer::new(translator))
///     .layer(RedactionLayer::new(rules));
/// // Compose with `.service(upstream)` to wrap an UpstreamService.
/// # let _ = layers;
/// # Ok::<(), mpx_redact::Error>(())
/// ```
#[derive(Clone)]
pub struct RedactionLayer {
    rules: Arc<Rules>,
    hmac_key: Arc<[u8]>,
    fallback: Option<Replacement>,
    attach_replacement_map: bool,
}

impl fmt::Debug for RedactionLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedactionLayer")
            .field("rules", &self.rules)
            .field("fallback", &self.fallback)
            .field("attach_replacement_map", &self.attach_replacement_map)
            .finish_non_exhaustive()
    }
}

impl RedactionLayer {
    /// Creates a redaction layer that rejects replacement collisions before dispatch.
    #[must_use]
    pub fn new(rules: Rules) -> Self {
        Self {
            rules: Arc::new(rules),
            hmac_key: Arc::from(DEFAULT_HMAC_KEY.as_bytes()),
            fallback: None,
            attach_replacement_map: false,
        }
    }

    /// Uses the supplied gateway secret for generated template replacements.
    ///
    /// The default is a fixed built-in key. Supply a deployment secret when
    /// replacements must use a private key or remain stable across deployments.
    #[must_use]
    pub fn with_hmac_key(mut self, key: impl AsRef<[u8]>) -> Self {
        self.hmac_key = Arc::from(key.as_ref());
        self
    }

    /// Rejects collisions with configured replacements. This is the default.
    #[must_use]
    pub fn with_strict(mut self) -> Self {
        self.fallback = None;
        self
    }

    /// Tries the supplied fallback when a replacement collides or an alias would
    /// join adjacent text. Fallbacks for permanent rules remain permanent.
    ///
    /// Choose a fallback that you expect to avoid collisions. An unavailable
    /// fallback rejects the request before dispatch.
    #[must_use]
    pub fn with_fallback(mut self, fallback: Replacement) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Attaches the issued [`mpx_redact::ReplacementMap`] to each response's extensions.
    ///
    /// The map holds the original values, including the originals of permanent
    /// masks in its forward entries. Only enable this when every later layer
    /// may see the unmasked values.
    #[must_use]
    pub const fn with_replacement_map(mut self) -> Self {
        self.attach_replacement_map = true;
        self
    }
}

impl<S> Layer<S> for RedactionLayer {
    type Service = Redaction<S>;

    fn layer(&self, inner: S) -> Self::Service {
        Redaction {
            inner,
            layer: self.clone(),
        }
    }
}

/// Normalized model service produced by [`RedactionLayer`].
///
/// The inner service must be [`Clone`] so redaction can release its readiness
/// reservation when a request is rejected. Wrap a service that cannot be cloned
/// in `tower::buffer::Buffer`.
#[derive(Debug, Clone)]
pub struct Redaction<S> {
    inner: S,
    layer: RedactionLayer,
}

impl<S> Service<http::Request<ModelRequest>> for Redaction<S>
where
    S: ModelService + Clone,
    S::Future: Send + 'static,
{
    type Response = http::Response<crate::ResponseBody>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx).map_err(Into::into)
    }

    fn call(&mut self, mut request: http::Request<ModelRequest>) -> Self::Future {
        let replacements = match mask_request(&self.layer, &mut request) {
            Ok(replacements) => replacements,
            Err(error) => {
                // Dropping the ready handle releases any reservation made by poll_ready.
                self.inner = self.inner.clone();
                return Box::pin(std::future::ready(Err(error)));
            }
        };
        let future = self.inner.call(request);
        let attach_replacement_map = self.layer.attach_replacement_map;
        Box::pin(async move {
            restore_response(
                future.await.map_err(Into::into)?,
                replacements,
                attach_replacement_map,
            )
        })
    }
}

fn mask_request(
    layer: &RedactionLayer,
    request: &mut http::Request<ModelRequest>,
) -> Result<ReplacementMap, BoxError> {
    if is_passthrough_request(request) {
        let protocol = request
            .context()
            .and_then(RequestContext::endpoint)
            .map(mpx_protocol::Endpoint::protocol);
        return Err(
            Error::invalid_request(protocol, "redaction requires a normalized model endpoint")
                .into(),
        );
    }
    let mut redactor = Redactor::new(&layer.rules).with_hmac_key(layer.hmac_key.as_ref());
    if let Some(session_id) = request.body().session_id.as_deref()
        && !session_id.trim().is_empty()
    {
        redactor = redactor.with_scope(session_id);
    }
    if let Some(fallback) = &layer.fallback {
        redactor = redactor.with_fallback(fallback.clone());
    }
    // Reserve across every field before masking any, so no issued replacement
    // collides with text already present elsewhere in the request.
    let mut visitor = RequestFieldVisitor {
        redactor: &mut redactor,
        pass: RequestPass::Reserve,
    };
    visitor.request(request.body_mut())?;
    visitor.pass = RequestPass::Mask;
    PromptBoundary::edit_request(request.body_mut(), |body| visitor.request(body))?;
    if let Some(context) = request.extensions_mut().get_mut::<RequestContext>() {
        context.discard_opaque_cache_metadata()?;
    }
    Ok(redactor.finish())
}

fn redaction_error(error: RedactionError) -> BoxError {
    let Some(api_error) = classify_error(&error) else {
        return error.into();
    };
    ServiceError::Api {
        error: Box::new(api_error),
        source: error.into(),
    }
    .into()
}

pub(crate) fn classify_error(error: &RedactionError) -> Option<ApiError> {
    let (kind, code) = match error {
        RedactionError::Blocked => (ApiErrorKind::Permission, "redaction_blocked"),
        RedactionError::ReplacementUnavailable { .. } => (
            ApiErrorKind::InvalidRequest,
            "redaction_replacement_unavailable",
        ),
        RedactionError::DetectorFailed { .. } => {
            (ApiErrorKind::Internal, "redaction_detector_failed")
        }
        _ => return None,
    };
    Some(
        ApiError::builder()
            .kind(kind)
            .message(error.to_string())
            .code(code)
            .build(),
    )
}

enum RequestPass {
    Reserve,
    Mask,
}

/// Walks the text leaves of content blocks, extension values, and JSON.
///
/// Implementors supply [`FieldWalker::string`], which rewrites a leaf in place
/// and reports whether it changed. Every walk method returns whether any
/// visited leaf changed.
trait FieldWalker {
    type Error: From<Error>;

    fn string(&mut self, text: &mut String) -> Result<bool, Self::Error>;

    /// Visits the raw text of a text block that holds a JSON container,
    /// before its leaves are visited.
    fn json_container_text(&mut self, _text: &str) {}

    fn blocks(&mut self, blocks: &mut [ContentBlock]) -> Result<bool, Self::Error> {
        let mut changed = false;
        for block in blocks {
            changed |= self.block(block)?;
            if let Some(extensions) = block.extensions_mut() {
                changed |= self.extensions(extensions)?;
            }
        }
        Ok(changed)
    }

    fn block(&mut self, block: &mut ContentBlock) -> Result<bool, Self::Error> {
        let namespaced = block.native_tool_call_name().is_some();
        match block {
            ContentBlock::Text { text, .. } => {
                let value = json_container(text);
                if value.is_some() {
                    self.json_container_text(text);
                }
                self.encoded_json(text, value)
            }
            ContentBlock::Refusal { text, .. } => self.string(text),
            ContentBlock::Reasoning { text, summary, .. } => {
                let mut changed = self.string(text)?;
                for item in summary {
                    changed |= self.string(item)?;
                }
                Ok(changed)
            }
            ContentBlock::ToolCall {
                name, arguments, ..
            } => {
                let mut changed = namespaced && self.string(name)?;
                changed |= match arguments {
                    ToolArguments::Text(text) => self.string(text),
                    ToolArguments::Json(text) => {
                        let value = serde_json::from_str(text).ok();
                        self.encoded_json(text, value)
                    }
                }?;
                Ok(changed)
            }
            ContentBlock::ToolResult {
                content,
                discovered_tools,
                ..
            } => {
                let mut changed = self.blocks(content)?;
                for tool in discovered_tools.iter_mut().flatten() {
                    changed |= self.tool(tool)?;
                }
                Ok(changed)
            }
            ContentBlock::WebSearchResult { query, results, .. } => {
                let mut changed = self.optional_string(query)?;
                for result in results {
                    changed |= self.optional_string(&mut result.title)?;
                    changed |= self.optional_string(&mut result.url)?;
                    changed |= self.optional_string(&mut result.text)?;
                    changed |= self.extensions(&mut result.extensions)?;
                }
                Ok(changed)
            }
            ContentBlock::Json { value, .. } => self.json_value(value),
            ContentBlock::Image {
                detail: Some(detail),
                ..
            } if detail.value().is_none() => {
                let mut text = detail.text().to_owned();
                let changed = self.string(&mut text)?;
                if changed {
                    *detail = EnumToken::unknown(text);
                }
                Ok(changed)
            }
            ContentBlock::Native { json, fallback, .. } => {
                let mut changed = self.json_value(json)?;
                changed |= self.blocks(fallback)?;
                Ok(changed)
            }
            _ => Ok(false),
        }
    }

    fn extensions(&mut self, extensions: &mut Extensions) -> Result<bool, Self::Error> {
        if extensions.is_empty() {
            return Ok(false);
        }
        self.json_values(extensions.values_mut())
    }

    fn tool(&mut self, tool: &mut Tool) -> Result<bool, Self::Error> {
        let namespaced = tool.namespace().is_some();
        let (name, description, schema, extensions) = match tool {
            Tool::Function {
                name,
                description,
                parameters,
                extensions,
                ..
            } => (name, description, Some(parameters), extensions),
            Tool::Custom {
                name,
                description,
                format,
                extensions,
                ..
            } => (name, description, format.as_mut(), extensions),
            Tool::Hosted {
                json, extensions, ..
            } => {
                let mut changed = self.json_value(json)?;
                changed |= self.extensions(extensions)?;
                return Ok(changed);
            }
            _ => return Ok(false),
        };
        let mut changed = namespaced && self.string(name)?;
        changed |= self.optional_string(description)?;
        if let Some(schema) = schema {
            changed |= self.json_value(schema)?;
        }
        changed |= self.extensions(extensions)?;
        Ok(changed)
    }

    fn json_values<'a>(
        &mut self,
        values: impl IntoIterator<Item = &'a mut Value>,
    ) -> Result<bool, Self::Error> {
        let mut changed = false;
        for value in values {
            changed |= self.json_value(value)?;
        }
        Ok(changed)
    }

    fn optional_string(&mut self, text: &mut Option<String>) -> Result<bool, Self::Error> {
        text.as_mut().map_or(Ok(false), |text| self.string(text))
    }

    fn enum_text<T: FromStr>(
        &mut self,
        token: &mut Option<EnumToken<T>>,
    ) -> Result<bool, Self::Error> {
        let Some(token) = token else { return Ok(false) };
        let mut text = token.text().to_owned();
        let changed = self.string(&mut text)?;
        if changed {
            *token = EnumToken::parse_text(text);
        }
        Ok(changed)
    }

    /// Walks `value`, the parsed form of `text`, and reserializes it into
    /// `text` if it changed. Unparsed text is visited as a single string.
    fn encoded_json(
        &mut self,
        text: &mut String,
        value: Option<Value>,
    ) -> Result<bool, Self::Error> {
        let Some(mut value) = value else {
            return self.string(text);
        };
        if !self.json_value(&mut value)? {
            return Ok(false);
        }
        *text = json_string(&value)?;
        Ok(true)
    }

    fn json_value(&mut self, value: &mut Value) -> Result<bool, Self::Error> {
        match value {
            Value::String(text) => self.string(text),
            Value::Array(values) => self.json_values(values),
            Value::Object(values) => self.json_values(values.values_mut()),
            Value::Null | Value::Bool(_) | Value::Number(_) => Ok(false),
        }
    }
}

impl<E, F> FieldWalker for F
where
    E: From<Error>,
    F: FnMut(&mut String) -> Result<bool, E>,
{
    type Error = E;

    fn string(&mut self, text: &mut String) -> Result<bool, E> {
        self(text)
    }
}

struct RequestFieldVisitor<'a, 'r> {
    redactor: &'a mut Redactor<'r>,
    pass: RequestPass,
}

impl FieldWalker for RequestFieldVisitor<'_, '_> {
    type Error = BoxError;

    fn string(&mut self, text: &mut String) -> Result<bool, BoxError> {
        match self.pass {
            RequestPass::Reserve => {
                self.redactor.reserve(text);
                Ok(false)
            }
            RequestPass::Mask => {
                let masked = self.redactor.mask(text).map_err(redaction_error)?;
                match masked {
                    Cow::Owned(masked) if masked != *text => {
                        *text = masked;
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
        }
    }

    fn json_container_text(&mut self, text: &str) {
        // Also reserve the serialized form of structured text blocks.
        if matches!(self.pass, RequestPass::Reserve) {
            self.redactor.reserve(text);
        }
    }
}

impl RequestFieldVisitor<'_, '_> {
    fn request(&mut self, request: &mut ModelRequest) -> Result<bool, BoxError> {
        let mut changed = false;
        for message in &mut request.messages {
            changed |= self.blocks(&mut message.content)?;
            changed |= self.extensions(&mut message.extensions)?;
        }
        for tool in &mut request.tools {
            changed |= self.tool(tool)?;
        }
        for value in request.metadata.values_mut() {
            changed |= self.json_value(value)?;
        }
        if let Some(cache) = &mut request.prompt_cache {
            changed |= self.optional_string(&mut cache.key)?;
            changed |= self.enum_text(&mut cache.retention)?;
        }
        changed |= self.optional_string(&mut request.safety_identifier)?;
        changed |= self.enum_text(&mut request.service_tier)?;
        if let Some(output_format) = &mut request.output_format {
            if let Some(schema) = &mut output_format.schema {
                changed |= self.json_value(schema)?;
            }
            changed |= self.extensions(&mut output_format.extensions)?;
        }
        changed |= self.extensions(&mut request.sampling.extensions)?;
        if let Some(reasoning) = &mut request.reasoning {
            changed |= self.extensions(&mut reasoning.extensions)?;
        }
        if let Some(choice) = request.tool_choice.as_mut()
            && let Some(ToolChoice::Native {
                protocol: mpx_protocol::Protocol::Responses,
                json,
            }) = choice.value_mut()
        {
            let mut choice_changed = false;
            if json["type"] == "allowed_tools" {
                for choice in json
                    .get_mut("tools")
                    .and_then(Value::as_array_mut)
                    .into_iter()
                    .flatten()
                {
                    if choice["namespace"].is_string() {
                        choice_changed |= self.json_value(choice)?;
                    }
                }
            } else if json["namespace"].is_string() {
                choice_changed |= self.json_value(json)?;
            }
            changed |= choice_changed;
        }
        changed |= self.extensions(&mut request.extensions)?;
        Ok(changed)
    }
}

/// Parses text that holds a JSON object or array, the only shapes redacted structurally.
fn json_container(text: &str) -> Option<Value> {
    serde_json::from_str::<Value>(text)
        .ok()
        .filter(|value| matches!(value, Value::Object(_) | Value::Array(_)))
}

fn restore_response(
    response: http::Response<crate::ResponseBody>,
    replacements: ReplacementMap,
    attach_replacement_map: bool,
) -> Result<http::Response<crate::ResponseBody>, BoxError> {
    if matches!(response.body(), crate::ResponseBody::Passthrough(_)) {
        return Err(Error::Body {
            message: "redaction requires a normalized model response".to_owned(),
        }
        .into());
    }
    let has_replacements = !replacements.is_empty();
    let (parts, body) = response.into_parts();
    let body = match body {
        crate::ResponseBody::Model(ModelResponseBody::Complete(mut response))
            if has_replacements =>
        {
            let mut restore = restoring(&replacements);
            restore.blocks(&mut response.content)?;
            restore.enum_text(&mut response.service_tier)?;
            restore.extensions(&mut response.extensions)?;
            restore.extensions(&mut response.usage.extensions)?;
            response.logprobs.clear();
            crate::ResponseBody::Model(ModelResponseBody::Complete(response))
        }
        crate::ResponseBody::Model(ModelResponseBody::Stream(events)) if has_replacements => {
            crate::ResponseBody::Model(ModelResponseBody::Stream(restore_stream(
                replacements.clone(),
                events,
            )))
        }
        body => body,
    };
    let mut response = http::Response::from_parts(parts, body);
    if attach_replacement_map {
        response.extensions_mut().insert(replacements);
    }
    Ok(response)
}

/// Returns a walker that restores replacements from `replacements`.
fn restoring(replacements: &ReplacementMap) -> impl FieldWalker<Error = Error> + '_ {
    |text: &mut String| Ok(restore_string(replacements, text))
}

fn restore_string(replacements: &ReplacementMap, text: &mut String) -> bool {
    match replacements.restore(text) {
        Cow::Owned(restored) => {
            *text = restored;
            true
        }
        Cow::Borrowed(_) => false,
    }
}

fn json_string(value: &Value) -> Result<String, Error> {
    serde_json::to_string(value).map_err(|error| Error::Internal {
        message: error.to_string(),
    })
}

/// Returns the block text that later deltas of the same kind extend.
fn block_text<'a>(
    block: &'a mut ContentBlock,
    replacements: &ReplacementMap,
) -> Option<(TextKind, &'a mut String)> {
    match block {
        ContentBlock::Text { text, .. } => Some((TextKind::Text, text)),
        ContentBlock::Refusal { text, .. } => Some((TextKind::Refusal, text)),
        ContentBlock::Reasoning { text, summary, .. } => {
            if !text.is_empty() || summary.is_empty() {
                for item in summary {
                    restore_string(replacements, item);
                }
                Some((TextKind::Reasoning, text))
            } else {
                // Summary deltas extend the last summary item.
                let (last, earlier) = summary.split_last_mut()?;
                for item in earlier {
                    restore_string(replacements, item);
                }
                Some((TextKind::ReasoningSummary, last))
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Text,
    Refusal,
    Reasoning,
    ReasoningSummary,
}

impl TextKind {
    const fn delta(self, text: String) -> BlockDelta {
        match self {
            Self::Text => BlockDelta::Text(text),
            Self::Refusal => BlockDelta::Refusal(text),
            Self::Reasoning => BlockDelta::Reasoning(text),
            Self::ReasoningSummary => BlockDelta::ReasoningSummary(text),
        }
    }
}

enum StreamField {
    Text(TextKind, Restorer),
    /// Text block content that is only whitespace so far.
    PendingText(String),
    /// Text block content that opens like JSON, restored incrementally with JSON escaping.
    JsonText(JsonRestorer),
    /// Tool call arguments, restored incrementally as JSON strings or raw text.
    JsonArguments(JsonRestorer),
    RawArguments(Restorer),
}

impl StreamField {
    /// Starts a text field and returns the restored text that can be emitted now.
    ///
    /// Text blocks that open like a JSON container use [`JsonRestorer`] so
    /// replacements inside string values stream with JSON escaping.
    fn text(kind: TextKind, replacements: &ReplacementMap, text: String) -> (Self, String) {
        if kind == TextKind::Text {
            let trimmed = text.trim_start();
            match trimmed.chars().next() {
                None => return (Self::PendingText(text), String::new()),
                Some('{') => match trimmed[1..].trim_start().chars().next() {
                    None => return (Self::PendingText(text), String::new()),
                    Some('"' | '}') => {
                        let mut restorer = replacements.json_restorer();
                        let emitted = restorer.push(&text);
                        return (Self::JsonText(restorer), emitted);
                    }
                    Some(_) => {}
                },
                Some('[') => {
                    let mut restorer = replacements.json_restorer();
                    let emitted = restorer.push(&text);
                    return (Self::JsonText(restorer), emitted);
                }
                Some(_) => {}
            }
        }
        let mut restorer = replacements.restorer();
        let emitted = restorer.push(&text);
        (Self::Text(kind, restorer), emitted)
    }

    const fn kind(&self) -> StreamFieldKind {
        match self {
            Self::Text(kind, _) => StreamFieldKind::Text(*kind),
            Self::PendingText(_) | Self::JsonText(_) => StreamFieldKind::Text(TextKind::Text),
            Self::JsonArguments(_) | Self::RawArguments(_) => StreamFieldKind::Arguments,
        }
    }

    fn finish(self, index: u32) -> Option<StreamEvent> {
        let delta = match self {
            Self::Text(kind, restorer) => {
                let text = restorer.finish();
                (!text.is_empty()).then(|| kind.delta(text))
            }
            Self::PendingText(text) => (!text.is_empty()).then_some(BlockDelta::Text(text)),
            Self::JsonText(restorer) => {
                let text = restorer.finish();
                (!text.is_empty()).then_some(BlockDelta::Text(text))
            }
            Self::JsonArguments(restorer) => {
                let text = restorer.finish();
                (!text.is_empty()).then_some(BlockDelta::ToolArguments(text))
            }
            Self::RawArguments(restorer) => {
                let text = restorer.finish();
                (!text.is_empty()).then_some(BlockDelta::ToolArguments(text))
            }
        };
        delta.map(|delta| StreamEvent::BlockDelta { index, delta })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamFieldKind {
    Text(TextKind),
    Arguments,
}

impl StreamFieldKind {
    const fn of_delta(delta: &BlockDelta) -> Option<Self> {
        match delta {
            // Scored text is restored as plain text or refusal text, so it
            // must flush a field of another kind first.
            BlockDelta::Text(_) | BlockDelta::ScoredText { refusal: false, .. } => {
                Some(Self::Text(TextKind::Text))
            }
            BlockDelta::Refusal(_) | BlockDelta::ScoredText { refusal: true, .. } => {
                Some(Self::Text(TextKind::Refusal))
            }
            BlockDelta::Reasoning(_) => Some(Self::Text(TextKind::Reasoning)),
            BlockDelta::ReasoningSummary(_) => Some(Self::Text(TextKind::ReasoningSummary)),
            BlockDelta::ToolArguments(_) => Some(Self::Arguments),
            _ => None,
        }
    }
}

/// Returns any buffered text that must precede this event.
fn flush_closing_field(
    event: &StreamEvent,
    fields: &mut BTreeMap<u32, StreamField>,
) -> Option<StreamEvent> {
    let index = match event {
        StreamEvent::BlockStart { index, .. } | StreamEvent::BlockStop { index } => index,
        StreamEvent::BlockDelta { index, delta }
            if fields.get(index).is_some_and(|field| {
                StreamFieldKind::of_delta(delta).is_some_and(|kind| kind != field.kind())
            }) =>
        {
            index
        }
        _ => return None,
    };
    fields.remove(index).and_then(|field| field.finish(*index))
}

fn restore_block_start(
    block: &mut ContentBlock,
    index: u32,
    fields: &mut BTreeMap<u32, StreamField>,
    replacements: &ReplacementMap,
) -> Result<(), Error> {
    let mut restore = restoring(replacements);
    if block.native_tool_call_name().is_some()
        && let ContentBlock::ToolCall { name, .. } = block
    {
        restore.string(name)?;
    }
    if let Some(extensions) = block.extensions_mut() {
        restore.extensions(extensions)?;
    }
    if let Some((kind, text)) = block_text(block, replacements) {
        let (field, restored) = StreamField::text(kind, replacements, std::mem::take(text));
        *text = restored;
        fields.insert(index, field);
    } else if let ContentBlock::ToolCall { arguments, .. } = block {
        let initial = arguments.as_str();
        let raw = arguments.is_text();
        if raw {
            let mut restorer = replacements.restorer();
            let emitted = restorer.push(initial);
            *arguments = ToolArguments::text(emitted);
            fields.insert(index, StreamField::RawArguments(restorer));
        } else if !initial.is_empty() && initial != "{}" {
            let mut restorer = replacements.json_restorer();
            let emitted = restorer.push(initial);
            *arguments = ToolArguments::json(emitted);
            fields.insert(index, StreamField::JsonArguments(restorer));
        }
    } else {
        restoring(replacements).block(block)?;
    }
    Ok(())
}

fn restore_event(
    event: &mut StreamEvent,
    fields: &mut BTreeMap<u32, StreamField>,
    replacements: &ReplacementMap,
) -> Result<bool, Error> {
    match event {
        StreamEvent::BlockStart { index, block } => {
            restore_block_start(block, *index, fields, replacements)?;
        }
        StreamEvent::MessageStart { extensions, .. }
        | StreamEvent::ResponseMetadata { extensions } => {
            restoring(replacements).extensions(extensions)?;
        }
        StreamEvent::ServiceTier { service_tier } => {
            restoring(replacements).enum_text(service_tier)?;
        }
        StreamEvent::UsageUpdate { usage } | StreamEvent::Usage { usage } => {
            restoring(replacements).extensions(&mut usage.extensions)?;
        }
        StreamEvent::BlockDelta {
            delta: BlockDelta::Annotation(annotation),
            ..
        } => {
            let mut restore = restoring(replacements);
            for value in annotation.fields.values_mut() {
                restore.json_value(value)?;
            }
        }
        StreamEvent::BlockDelta {
            delta: BlockDelta::Native { json, .. },
            ..
        } => {
            restoring(replacements).json_value(json)?;
        }
        StreamEvent::BlockDelta { index, delta } => {
            if let BlockDelta::ScoredText { text, refusal, .. } = delta {
                if text.is_empty() {
                    return Ok(false);
                }
                let text = std::mem::take(text);
                *delta = if *refusal {
                    BlockDelta::Refusal(text)
                } else {
                    BlockDelta::Text(text)
                };
            }
            let Some(kind) = StreamFieldKind::of_delta(delta) else {
                return Ok(true);
            };
            let field = fields.entry(*index).or_insert_with(|| match kind {
                StreamFieldKind::Text(kind) => {
                    StreamField::text(kind, replacements, String::new()).0
                }
                StreamFieldKind::Arguments => {
                    StreamField::JsonArguments(replacements.json_restorer())
                }
            });
            return match (field, delta) {
                (field @ StreamField::PendingText(_), BlockDelta::Text(text)) => {
                    let StreamField::PendingText(pending) = field else {
                        unreachable!("matched a pending text field")
                    };
                    pending.push_str(text);
                    let (next, restored) =
                        StreamField::text(TextKind::Text, replacements, std::mem::take(pending));
                    *field = next;
                    *text = restored;
                    Ok(!text.is_empty())
                }
                (StreamField::JsonText(restorer), BlockDelta::Text(text))
                | (StreamField::JsonArguments(restorer), BlockDelta::ToolArguments(text)) => {
                    *text = restorer.push(text);
                    Ok(!text.is_empty())
                }
                (
                    StreamField::Text(_, restorer),
                    BlockDelta::Text(text)
                    | BlockDelta::Refusal(text)
                    | BlockDelta::Reasoning(text)
                    | BlockDelta::ReasoningSummary(text),
                )
                | (StreamField::RawArguments(restorer), BlockDelta::ToolArguments(text)) => {
                    *text = restorer.push(text);
                    Ok(!text.is_empty())
                }
                _ => unreachable!("the previous field was flushed before its kind changed"),
            };
        }
        _ => {}
    }
    Ok(true)
}

/// Reports a stream restoration failure as a body error.
fn stream_error(error: &Error) -> Error {
    Error::Body {
        message: error.to_string(),
    }
}

fn restore_stream(replacements: ReplacementMap, mut events: EventStream) -> EventStream {
    EventStream::from_stream(async_stream::try_stream! {
        let mut fields = BTreeMap::<u32, StreamField>::new();
        while let Some(item) = events.next().await {
            let mut event = item?;
            if matches!(event, StreamEvent::Error { .. }) {
                yield event;
                return;
            }
            if matches!(event, StreamEvent::MessageStart { .. } | StreamEvent::MessageStop { .. }) {
                for (index, field) in std::mem::take(&mut fields) {
                    if let Some(tail) = field.finish(index) {
                        yield tail;
                    }
                }
            } else if let Some(tail) = flush_closing_field(&event, &mut fields) {
                yield tail;
            }
            if restore_event(&mut event, &mut fields, &replacements).map_err(|error| stream_error(&error))? {
                yield event;
            }
        }
        for (index, field) in fields {
            if let Some(tail) = field.finish(index) {
                yield tail;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use crate::transport::HttpTranslator as _;
    use futures_util::FutureExt;

    use super::*;
    use mpx_redact::Matcher;

    fn replacement() -> Replacement {
        Replacement::marker("SECRET").unwrap()
    }

    #[test]
    fn masks_namespaced_tool_identifiers_in_the_responses_request() {
        let translator = mpx_protocol::Translator::default();
        let named = serde_json::json!({"type": "function", "namespace": "hidden_ns", "name": "hidden_tool"});
        for choice in [
            named.clone(),
            serde_json::json!({"type": "allowed_tools", "mode": "auto", "tools": [named]}),
        ] {
            let wire = serde_json::json!({
                "model": "test",
                "tools": [{"type": "namespace", "name": "hidden_ns", "tools": [
                    {"type": "function", "name": "hidden_tool", "parameters": {}}
                ]}],
                "tool_choice": choice,
                "input": [
                    {"type": "function_call", "namespace": "hidden_ns", "name": "hidden_tool", "call_id": "c", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c", "output": "done"}
                ]
            });
            let request = http::Request::post("/v1/responses")
                .body(wire.to_string().into())
                .unwrap();
            let mut request = translator.decode_http_request(request).unwrap();
            let layer = RedactionLayer::new(Rules::new([
                (Matcher::literal("hidden_ns"), Replacement::mask("safe_ns")),
                (
                    Matcher::literal("hidden_tool"),
                    Replacement::mask("safe_tool"),
                ),
            ]));
            let _ = mask_request(&layer, &mut request).unwrap();
            let tool = &request.body().tools[0];
            assert_eq!(tool.name(), Some("safe_tool"));
            assert_eq!(tool.namespace(), Some("safe_ns"));

            let encoded = translator
                .encode_http_request(&request, mpx_protocol::Protocol::Responses)
                .unwrap();
            let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
            assert_eq!(wire["tools"][0]["name"], "safe_ns");
            assert_eq!(wire["tools"][0]["tools"][0]["name"], "safe_tool");
            let choice = &wire["tool_choice"];
            let selected = choice.pointer("/tools/0").unwrap_or(choice);
            for item in [selected, &wire["input"][0]] {
                assert_eq!(item["namespace"], "safe_ns");
                assert_eq!(item["name"], "safe_tool");
            }
        }
    }

    #[tokio::test]
    async fn restores_interleaved_fields_and_flushes_truncated_tokens_at_block_end() {
        let rules = Rules::new([
            (Matcher::literal("first"), replacement()),
            (Matcher::literal("second"), replacement()),
        ]);
        let mut redactor = Redactor::new(&rules);
        let first = redactor.mask("first").unwrap().into_owned();
        let second = redactor.mask("second").unwrap().into_owned();
        let replacements = redactor.finish();
        let first_split = first.len() / 2;
        let second_split = second.len() / 2;
        let events = EventStream::from_events(vec![
            StreamEvent::BlockStart {
                index: 1,
                block: ContentBlock::text(format!("opening {}", &first[..first_split])),
            },
            StreamEvent::BlockStart {
                index: 2,
                block: ContentBlock::Refusal {
                    text: second[..second_split].to_owned(),
                    extensions: Extensions::new(),
                },
            },
            StreamEvent::BlockDelta {
                index: 1,
                delta: BlockDelta::Text(first[first_split..].to_owned()),
            },
            StreamEvent::BlockDelta {
                index: 2,
                delta: BlockDelta::Refusal(format!("{} {{{{SECRET_", &second[second_split..])),
            },
            StreamEvent::BlockStop { index: 2 },
            StreamEvent::BlockStop { index: 1 },
        ]);
        let actual = restore_stream(replacements, events).into_events().await.unwrap();
        assert_eq!(
            actual,
            [
                StreamEvent::BlockStart {
                    index: 1,
                    block: ContentBlock::text("opening ")
                },
                StreamEvent::BlockStart {
                    index: 2,
                    block: ContentBlock::Refusal {
                        text: String::new(),
                        extensions: Extensions::new(),
                    }
                },
                StreamEvent::BlockDelta {
                    index: 1,
                    delta: BlockDelta::Text("first".to_owned())
                },
                StreamEvent::BlockDelta {
                    index: 2,
                    delta: BlockDelta::Refusal("second ".to_owned())
                },
                StreamEvent::BlockDelta {
                    index: 2,
                    delta: BlockDelta::Refusal("{{SECRET_".to_owned())
                },
                StreamEvent::BlockStop { index: 2 },
                StreamEvent::BlockStop { index: 1 },
            ]
        );
    }

    #[tokio::test]
    async fn streamed_json_text_restores_escaped_values_and_leaves_keys_unchanged() {
        let secret = "a\"\\\n\0末";
        let rules = Rules::new([(Matcher::literal(secret), replacement())]);
        for close_block in [false, true] {
            let mut redactor = Redactor::new(&rules);
            let marker = redactor.mask(secret).unwrap().into_owned();
            let replacements = redactor.finish();
            let marker = marker.as_str();
            let masked =
                serde_json::json!({marker: "key stays", "value": marker, "nested": [marker, 42]})
                    .to_string();
            let expected =
                serde_json::json!({marker: "key stays", "value": secret, "nested": [secret, 42]});
            let mut events = vec![StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::text(" "),
            }];
            for ch in masked.chars() {
                events.push(StreamEvent::BlockDelta {
                    index: 0,
                    delta: BlockDelta::Text(ch.to_string()),
                });
            }
            if close_block {
                events.push(StreamEvent::BlockStop { index: 0 });
                events.push(StreamEvent::BlockStart {
                    index: 1,
                    block: ContentBlock::text(format!("plain {marker}")),
                });
            } else {
                events.push(StreamEvent::MessageStop {
                    stop_reason: mpx_protocol::StopReason::EndTurn.into(),
                });
            }
            let actual = restore_stream(replacements, EventStream::from_events(events))
                .into_events()
                .await
                .unwrap();
            let mut block0_deltas = 0;
            let mut block0 = String::new();
            let mut block1 = String::new();
            for event in &actual {
                match event {
                    StreamEvent::BlockStart {
                        index: 0,
                        block: ContentBlock::Text { text, .. },
                    } => block0.push_str(text),
                    StreamEvent::BlockDelta {
                        index: 0,
                        delta: BlockDelta::Text(text),
                    } => {
                        block0_deltas += 1;
                        block0.push_str(text);
                    }
                    StreamEvent::BlockStart {
                        index: 1,
                        block: ContentBlock::Text { text, .. },
                    }
                    | StreamEvent::BlockDelta {
                        index: 1,
                        delta: BlockDelta::Text(text),
                    } => block1.push_str(text),
                    _ => {}
                }
            }
            assert!(
                block0_deltas > 1,
                "JSON text should stream incrementally, got {block0_deltas} delta(s)"
            );
            let parsed: Value = serde_json::from_str(&block0).unwrap();
            assert_eq!(parsed, expected, "close_block={close_block}");
            if close_block {
                assert_eq!(block1, format!("plain {secret}"));
            }
        }
    }

    #[tokio::test]
    async fn restores_streamed_reasoning_and_summaries() {
        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let marker = redactor.mask("private").unwrap().into_owned();
        let replacements = redactor.finish();
        let split = marker.len() / 2;
        let events = EventStream::from_events(vec![
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::Reasoning {
                    text: String::new(),
                    summary: Vec::new(),
                    seal: None,
                    redacted: false,
                    extensions: Extensions::new(),
                },
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Reasoning(format!("think {}", &marker[..split])),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Reasoning(marker[split..].to_owned()),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::ReasoningSummary(format!("sum {marker}")),
            },
            StreamEvent::BlockStop { index: 0 },
        ]);
        let actual = restore_stream(replacements, events).into_events().await.unwrap();
        let mut reasoning = String::new();
        let mut summary = String::new();
        for event in &actual {
            match event {
                StreamEvent::BlockDelta {
                    delta: BlockDelta::Reasoning(text),
                    ..
                } => reasoning.push_str(text),
                StreamEvent::BlockDelta {
                    delta: BlockDelta::ReasoningSummary(text),
                    ..
                } => summary.push_str(text),
                _ => {}
            }
        }
        assert_eq!(reasoning, "think private");
        assert_eq!(summary, "sum private");
        assert_eq!(actual.last(), Some(&StreamEvent::BlockStop { index: 0 }));
    }

    #[test]
    fn emits_safe_text_while_upstream_is_pending() {
        let events = EventStream::from_stream(async_stream::stream! {
            yield Ok(StreamEvent::BlockStart { index: 1, block: ContentBlock::text("safe {{SECRET_") });
            std::future::pending::<()>().await;
        });
        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let _ = redactor.mask("private").unwrap();
        let mut restored = restore_stream(redactor.finish(), events);
        assert_eq!(
            restored.next().now_or_never().unwrap().unwrap().unwrap(),
            StreamEvent::BlockStart {
                index: 1,
                block: ContentBlock::text("safe ")
            }
        );
        assert!(restored.next().now_or_never().is_none());
    }
}
