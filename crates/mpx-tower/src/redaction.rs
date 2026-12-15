use std::{
    borrow::Cow,
    collections::BTreeMap,
    fmt,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures_util::StreamExt;
use mpx_codec::{Error, EventStream, ModelResponseBody, RequestContext, RequestExt as _};
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, EnumToken, Extensions, MediaSource, ModelRequest,
    StreamEvent, Tool, ToolArguments, ToolChoice, prompt_cache::PromptBoundary,
};
use serde_json::{Map, Value};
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
/// use a versioned HMAC-SHA-256 derivation scoped to the original session ID.
/// The outbound session ID is itself subject to the rules, including its
/// forwarded aliases and the JSON form of Messages `metadata.user_id`.
/// JSON keys stay intact and every string value is visited, including
/// the values of repeated keys.
///
/// A match in a role or generation-setting label, stop sequence, media MIME
/// type, media URL, file ID, blob URI or digest, schema name, image detail or
/// audio format,
/// unqualified tool name or selection, or non-namespaced native tool choice
/// rejects the request. Changing these fields could redirect a fetch or break
/// generation or tool selection. Namespaced tool names and Responses' namespaced
/// selections are masked consistently with their declarations. Rules do not
/// inspect binary media, opaque reasoning seals, model IDs, or provider
/// correlation IDs.
/// Raw passthrough routes are rejected. The client must be trusted to receive the restored values,
/// since the upstream can echo any replacement it received.
/// Streamed text beginning with a JSON object or array and JSON tool arguments
/// are restored incrementally with JSON string escaping and unchanged object keys.
///
/// Call [`RedactionLayer::with_replacement_map`] to attach the issued
/// [`mpx_redact::ReplacementMap`] to each response's Rust extensions.
///
/// ```
/// use mpx_codec::Transcoder;
/// use mpx_redact::{Matcher, Replacement, Rules};
/// use mpx_tower::{IngressLayer, RedactionLayer};
/// use tower::ServiceBuilder;
///
/// let transcoder = Transcoder::default();
/// let rule = (
///     Matcher::regex(r"\bID-[0-9]+\b")?,
///     Replacement::marker("SECRET")?,
/// );
/// let rules = Rules::new([rule]);
/// let layers = ServiceBuilder::new()
///     .layer(IngressLayer::new(transcoder))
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
            .map(mpx_codec::Endpoint::protocol);
        return Err(Error::invalid_request(
            protocol,
            "redaction requires a normalized model endpoint",
        )
        .into());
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

    /// A value that must remain unchanged on the wire. Only the outbound
    /// visitor needs to check these values against its rules.
    fn unchanged(&mut self, _text: &str) -> Result<(), Self::Error> {
        Ok(())
    }

    fn media(&mut self, media: &mut MediaSource) -> Result<bool, Self::Error> {
        match media {
            MediaSource::Url { url, media_type } => {
                self.unchanged(url)?;
                if let Some(media_type) = media_type {
                    self.unchanged(media_type)?;
                }
            }
            MediaSource::Base64 { media_type, .. } => self.unchanged(media_type)?,
            MediaSource::File {
                file_id,
                media_type,
                ..
            } => {
                self.unchanged(file_id)?;
                if let Some(media_type) = media_type {
                    self.unchanged(media_type)?;
                }
            }
            MediaSource::Blob(blob) => {
                if let Some(digest) = &blob.digest {
                    self.unchanged(digest)?;
                }
                if let Some(uri) = &blob.uri {
                    self.unchanged(uri)?;
                }
                self.unchanged(&blob.media_type)?;
                return self.optional_string(&mut blob.filename);
            }
        }
        Ok(false)
    }

    /// Visits the raw text of a text block that holds a JSON container,
    /// before its leaves are visited.
    fn json_container_text(&mut self, _text: &str) {}

    fn blocks(&mut self, blocks: &mut [Block]) -> Result<bool, Self::Error> {
        let mut changed = false;
        for block in blocks {
            changed |= self.block(block.into())?;
            if let Some(extensions) = block.extensions_mut() {
                changed |= self.extensions(extensions)?;
            }
        }
        Ok(changed)
    }

    fn annotation(
        &mut self,
        source: &mut mpx_model::AnnotationSource,
        fields: &mut Map<String, Value>,
    ) -> Result<bool, Self::Error> {
        let mut changed = false;
        if let mpx_model::AnnotationSource::Url(url) | mpx_model::AnnotationSource::File(url) =
            source
        {
            changed |= self.string(url)?;
        }
        Ok(changed | self.json_values(fields.values_mut())?)
    }

    fn citations(&mut self, citations: &mut [mpx_model::Citation]) -> Result<bool, Self::Error> {
        let mut changed = false;
        for citation in citations {
            changed |= self.optional_string(&mut citation.uri)?;
            changed |= self.optional_string(&mut citation.title)?;
            changed |= self.optional_string(&mut citation.cited_text)?;
            changed |= self.extensions(&mut citation.extensions)?;
        }
        Ok(changed)
    }

    /// Restores user-controlled text in an API error. Provider-assigned
    /// correlation IDs such as `request_id` stay untouched.
    fn api_error(&mut self, error: &mut ApiError) -> Result<bool, Self::Error> {
        let mut changed = self.string(&mut error.message)?;
        changed |= self.optional_string(&mut error.code)?;
        changed |= self.optional_string(&mut error.param)?;
        Ok(changed)
    }

    fn scoped_name(&mut self, name: &mut mpx_model::ToolName) -> Result<bool, Self::Error> {
        let Some(ns) = &mut name.namespace else {
            self.unchanged(&name.local)?;
            return Ok(false);
        };
        let mut changed = self.string(&mut name.local)?;
        let mut value = String::from(std::mem::take(ns));
        changed |= self.string(&mut value)?;
        *ns = value.into_boxed_str();
        Ok(changed)
    }

    fn output(&mut self, output: &mut mpx_model::ToolOutput) -> Result<bool, Self::Error> {
        let mut changed = false;
        match output {
            mpx_model::ToolOutput::Discovery(tools) => {
                for tool in tools {
                    changed |= self.tool(tool)?;
                }
            }
            mpx_model::ToolOutput::Content(parts) => {
                for mut part in parts.payloads_mut() {
                    if let Some(ext) = part.extensions_mut() {
                        changed |= self.extensions(ext)?;
                    }
                    changed |= self.block(part)?;
                }
            }
        }
        Ok(changed)
    }

    fn block(&mut self, block: mpx_model::BlockMut<'_>) -> Result<bool, Self::Error> {
        match block {
            mpx_model::BlockMut::Text(part) => {
                let mut changed = false;
                part.edit_annotations(|source, fields| {
                    changed |= self.annotation(source, fields)?;
                    Ok::<_, Self::Error>(())
                })?;
                part.edit_clearing_spans(|text| Ok(changed | self.encoded_json(text, true)?))
            }
            mpx_model::BlockMut::Refusal(mpx_model::RefusalBlock { text, .. }) => self.string(text),
            mpx_model::BlockMut::Reasoning(block) => block
                .edit_visible(|text, summary| {
                    let mut changed = self.string(text)?;
                    for item in summary {
                        changed |= self.string(&mut item.text)?;
                        changed |= self.extensions(&mut item.extensions)?;
                    }
                    Ok(changed)
                })
                .unwrap_or(Ok(false)),
            mpx_model::BlockMut::ToolCall(call) => {
                let mut changed = self.scoped_name(&mut call.name)?;
                changed |= match &mut call.arguments {
                    ToolArguments::Text(text) => self.string(text),
                    ToolArguments::Json(text) => self.encoded_json(text, false),
                }?;
                Ok(changed)
            }
            mpx_model::BlockMut::ToolResult(result) => {
                if let Some(name) = &result.name {
                    self.unchanged(name)?;
                }
                self.output(&mut result.output)
            }
            mpx_model::BlockMut::WebSearchResult(mpx_model::WebSearchResultBlock {
                query,
                results,
                ..
            }) => {
                let mut changed = self.optional_string(query)?;
                for result in results {
                    changed |= self.optional_string(&mut result.title)?;
                    changed |= self.optional_string(&mut result.url)?;
                    changed |= self.optional_string(&mut result.text)?;
                    changed |= self.extensions(&mut result.extensions)?;
                }
                Ok(changed)
            }
            mpx_model::BlockMut::Json(mpx_model::JsonBlock { value, .. }) => self.json_value(value),
            mpx_model::BlockMut::Image(image) => {
                let changed = self.media(&mut image.source)?;
                if let Some(detail) = &mut image.detail {
                    self.unchanged(detail.text())?;
                    if let Some(value) = detail.value() {
                        self.unchanged(<&str>::from(*value))?;
                    }
                }
                Ok(changed)
            }
            mpx_model::BlockMut::Audio(audio) => {
                let changed = self.media(&mut audio.source)?;
                if let Some(format) = &audio.format {
                    self.unchanged(format.text())?;
                    if let Some(value) = format.value() {
                        self.unchanged(<&str>::from(*value))?;
                    }
                }
                Ok(changed)
            }
            mpx_model::BlockMut::File(file) => {
                Ok(self.media(&mut file.source)? | self.optional_string(&mut file.filename)?)
            }
            mpx_model::BlockMut::Native(mpx_model::NativeBlock { json, fallback, .. }) => {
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
        let (name, description, schema, metadata, extensions) = match tool {
            Tool::Function {
                name,
                description,
                parameters,
                metadata,
                extensions,
                ..
            } => (
                name,
                description,
                Some(parameters),
                metadata.as_deref_mut(),
                extensions,
            ),
            Tool::Custom {
                name,
                description,
                format,
                extensions,
                ..
            } => (name, description, format.as_mut(), None, extensions),
            Tool::Hosted {
                json, extensions, ..
            } => {
                let mut changed = self.json_value(json)?;
                changed |= self.extensions(extensions)?;
                return Ok(changed);
            }
        };
        let mut changed = if namespaced {
            self.string(name)?
        } else {
            self.unchanged(name)?;
            false
        };
        changed |= self.optional_string(description)?;
        if let Some(schema) = schema {
            changed |= self.json_value(schema)?;
        }
        if let Some(metadata) = metadata {
            changed |= self.optional_string(&mut metadata.title)?;
            if let Some(schema) = &mut metadata.output_schema {
                changed |= self.json_value(schema)?;
            }
            if let Some(annotations) = &mut metadata.annotations {
                changed |= self.json_value(annotations)?;
            }
            changed |= self.optional_string(&mut metadata.mcp_server)?;
            changed |= self.optional_string(&mut metadata.identifier)?;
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

    fn enum_text<T>(&mut self, token: &mut Option<EnumToken<T>>) -> Result<bool, Self::Error>
    where
        EnumToken<T>: From<String>,
    {
        let Some(token) = token else { return Ok(false) };
        let mut text = token.text().to_owned();
        let changed = self.string(&mut text)?;
        if changed {
            *token = text.into();
        }
        Ok(changed)
    }

    /// Visit string values in wire order. Materializing a map would discard
    /// all but the last value of a repeated key and leave earlier values unexamined.
    fn encoded_json(
        &mut self,
        text: &mut String,
        container_only: bool,
    ) -> Result<bool, Self::Error> {
        if (container_only && !text.trim_ascii_start().starts_with(['{', '[']))
            || serde_json::from_str::<serde::de::IgnoredAny>(text).is_err()
        {
            return self.string(text);
        }
        if container_only {
            self.json_container_text(text);
        }

        // The document has been validated, so a string followed by a colon
        // is a key. Let serde handle escapes and delimit each complete string.
        let mut rest = text.as_str();
        let mut copied = 0;
        let mut output = String::new();
        while let Some(quote) = rest.find('"') {
            rest = &rest[quote..];
            let start = text.len() - rest.len();
            let mut strings = serde_json::Deserializer::from_str(rest).into_iter::<String>();
            let Some(Ok(mut value)) = strings.next() else {
                return Err(
                    Error::invalid_request(None, "invalid JSON string during redaction").into(),
                );
            };
            rest = &rest[strings.byte_offset()..];
            if rest.trim_ascii_start().starts_with(':') || !self.string(&mut value)? {
                continue;
            }
            output.push_str(&text[copied..start]);
            output.push_str(
                &serde_json::to_string(&value).map_err(|err| Error::Internal {
                    message: err.to_string(),
                })?,
            );
            copied = text.len() - rest.len();
        }
        if copied == 0 {
            return Ok(false);
        }
        output.push_str(&text[copied..]);
        *text = output;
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

    fn unchanged(&mut self, text: &str) -> Result<(), BoxError> {
        if matches!(self.pass, RequestPass::Reserve) {
            self.redactor
                .reserve_unmasked(text)
                .map_err(redaction_error)?;
        }
        Ok(())
    }

    fn json_container_text(&mut self, text: &str) {
        // Also reserve the serialized form of structured text blocks.
        if matches!(self.pass, RequestPass::Reserve) {
            self.redactor.reserve(text);
        }
    }
}

impl RequestFieldVisitor<'_, '_> {
    fn unchanged_json(&mut self, value: &Value) -> Result<(), BoxError> {
        match value {
            Value::String(text) => self.unchanged(text),
            Value::Array(values) => {
                for value in values {
                    self.unchanged_json(value)?;
                }
                Ok(())
            }
            Value::Object(values) => {
                for value in values.values() {
                    self.unchanged_json(value)?;
                }
                Ok(())
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
        }
    }

    fn namespaced_selection(object: &Map<String, Value>) -> bool {
        matches!(
            object.get("type").and_then(Value::as_str),
            Some("function" | "custom")
        ) && object.get("namespace").is_some_and(Value::is_string)
            && object.get("name").is_some_and(Value::is_string)
    }

    fn responses_selection_item(&mut self, item: &mut Value) -> Result<bool, BoxError> {
        let Some(object) = item.as_object_mut() else {
            self.unchanged_json(item)?;
            return Ok(false);
        };
        if !Self::namespaced_selection(object) {
            for value in object.values() {
                self.unchanged_json(value)?;
            }
            return Ok(false);
        }
        let mut changed = false;
        for (key, value) in object {
            if matches!(key.as_str(), "namespace" | "name")
                && let Value::String(text) = value
            {
                changed |= self.string(text)?;
            } else {
                self.unchanged_json(value)?;
            }
        }
        Ok(changed)
    }

    fn responses_native_tool_choice(&mut self, json: &mut Value) -> Result<bool, BoxError> {
        let Some(object) = json.as_object_mut() else {
            self.unchanged_json(json)?;
            return Ok(false);
        };
        if object.get("type").and_then(Value::as_str) == Some("allowed_tools") {
            let mut changed = false;
            for (key, value) in object {
                if key == "tools"
                    && let Value::Array(items) = value
                {
                    for item in items {
                        changed |= self.responses_selection_item(item)?;
                    }
                } else {
                    self.unchanged_json(value)?;
                }
            }
            return Ok(changed);
        }
        if Self::namespaced_selection(object) {
            let mut changed = false;
            for (key, value) in object {
                if matches!(key.as_str(), "namespace" | "name")
                    && let Value::String(text) = value
                {
                    changed |= self.string(text)?;
                } else {
                    self.unchanged_json(value)?;
                }
            }
            return Ok(changed);
        }
        for value in object.values() {
            self.unchanged_json(value)?;
        }
        Ok(false)
    }

    fn tool_choice(&mut self, choice: &mut ToolChoice) -> Result<bool, BoxError> {
        match choice {
            ToolChoice::Named(name) | ToolChoice::NamedCustom(name) => self.unchanged(name)?,
            ToolChoice::AllowedFunctions { names, .. } => {
                for name in names {
                    self.unchanged(name)?;
                }
            }
            _ => {}
        }
        match choice {
            ToolChoice::Native {
                protocol: mpx_model::Protocol::Responses,
                json,
            } => self.responses_native_tool_choice(json),
            ToolChoice::Native { json, .. } => {
                self.unchanged_json(json)?;
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn request(&mut self, request: &mut ModelRequest) -> Result<bool, BoxError> {
        let mut changed = false;
        for message in &mut request.messages {
            self.unchanged(message.role.text())?;
            if let Some(role) = message.role.value() {
                self.unchanged(role.as_str())?;
            }
            changed |= self.blocks(&mut message.content)?;
            changed |= self.extensions(&mut message.extensions)?;
        }
        for tool in &mut request.tools {
            changed |= self.tool(tool)?;
        }
        changed |= self.optional_string(&mut request.session_id)?;
        for (key, value) in &mut request.metadata {
            // Messages can carry a second, JSON-encoded copy of the session
            // in user_id, including escapes and repeated fields.
            changed |= match value {
                Value::String(text) if key == "user_id" => self.encoded_json(text, true)?,
                _ => self.json_value(value)?,
            };
        }
        changed |= self.enum_text(&mut request.service_tier)?;
        for stop in &request.sampling.stop_sequences {
            self.unchanged(stop)?;
        }
        if let Some(output_format) = &mut request.output_format {
            self.unchanged(output_format.kind.text())?;
            if let Some(kind) = output_format.kind.value() {
                self.unchanged(<&str>::from(*kind))?;
            }
            if let Some(name) = &output_format.name {
                self.unchanged(name)?;
            }
            if let Some(schema) = &mut output_format.schema {
                changed |= self.json_value(schema)?;
            }
            changed |= self.extensions(&mut output_format.extensions)?;
        }
        changed |= self.extensions(&mut request.sampling.extensions)?;
        if let Some(reasoning) = &mut request.reasoning {
            if let Some(effort) = &reasoning.effort {
                self.unchanged(effort.text())?;
                if let Some(value) = effort.value() {
                    self.unchanged(<&str>::from(*value))?;
                }
            }
            if let Some(summary) = &reasoning.summary {
                self.unchanged(summary.text())?;
                if let Some(value) = summary.value() {
                    self.unchanged(<&str>::from(*value))?;
                }
            }
            changed |= self.extensions(&mut reasoning.extensions)?;
        }
        if let Some(choice) = &request.tool_choice
            && choice.value().is_none()
        {
            self.unchanged(choice.text())?;
        }
        if let Some(choice) = &mut request.tool_choice
            && let Some(result) = choice.edit_value(|value| self.tool_choice(value))
        {
            changed |= result?;
        }
        changed |= self.extensions(&mut request.extensions)?;
        Ok(changed)
    }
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
            restore.citations(&mut response.citations)?;
            restore.enum_text(&mut response.service_tier)?;
            restore.extensions(&mut response.extensions)?;
            restore.extensions(&mut response.usage.extensions)?;
            crate::ResponseBody::Model(ModelResponseBody::Complete(response))
        }
        crate::ResponseBody::Model(ModelResponseBody::Error(mut error)) if has_replacements => {
            restoring(&replacements).api_error(&mut error)?;
            crate::ResponseBody::Model(ModelResponseBody::Error(error))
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

// Reasoning text and every indexed summary can be streamed concurrently.
// A partial replacement marker belongs to exactly one of these fields.
type StreamFields = BTreeMap<(u32, Option<u32>), StreamField>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Text,
    Refusal,
    Reasoning,
    SummaryPart(u32),
}

impl TextKind {
    const fn delta(self, text: String) -> BlockDelta {
        match self {
            Self::Text => BlockDelta::Text(text),
            Self::Refusal => BlockDelta::Refusal(text),
            Self::Reasoning => BlockDelta::Reasoning(text),
            Self::SummaryPart(index) => BlockDelta::SummaryPart {
                extensions: Extensions::new(),
                index,
                text,
            },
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
            BlockDelta::Text(_) => Some(Self::Text(TextKind::Text)),
            BlockDelta::Refusal(_) => Some(Self::Text(TextKind::Refusal)),
            BlockDelta::Reasoning(_) => Some(Self::Text(TextKind::Reasoning)),
            BlockDelta::SummaryPart { index, .. } => {
                Some(Self::Text(TextKind::SummaryPart(*index)))
            }

            BlockDelta::ToolArguments(_) => Some(Self::Arguments),
            _ => None,
        }
    }
}

fn restore_block_start(
    block: &mut Block,
    index: u32,
    fields: &mut StreamFields,
    replacements: &ReplacementMap,
) -> Result<(), Error> {
    let mut restore = restoring(replacements);
    if let Block::ToolCall(call) = block {
        restore.scoped_name(&mut call.name)?;
    }
    if let Some(extensions) = block.extensions_mut() {
        restore.extensions(extensions)?;
    }
    let mut start_text = |kind, text: &mut String| {
        let (field, restored) = StreamField::text(kind, replacements, std::mem::take(text));
        *text = restored;
        let part = match kind {
            TextKind::SummaryPart(i) => Some(i),
            _ => None,
        };
        fields.insert((index, part), field);
    };
    match block {
        Block::Text(text) => {
            text.edit_annotations(|source, fields| restore.annotation(source, fields).map(|_| ()))?;
            text.edit_clearing_spans(|text| start_text(TextKind::Text, text));
        }
        Block::Refusal(mpx_model::RefusalBlock { text, .. }) => {
            start_text(TextKind::Refusal, text);
        }
        Block::Reasoning(block) => {
            block
                .edit_visible(|text, summary| -> Result<(), Error> {
                    start_text(TextKind::Reasoning, text);
                    for (i, item) in (0u32..).zip(summary) {
                        restore.extensions(&mut item.extensions)?;
                        start_text(TextKind::SummaryPart(i), &mut item.text);
                    }
                    Ok(())
                })
                .transpose()?;
        }
        Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) => {
            let initial = arguments.as_str();
            let raw = arguments.is_text();
            if raw {
                let mut restorer = replacements.restorer();
                let emitted = restorer.push(initial);
                *arguments = ToolArguments::text(emitted);
                fields.insert((index, None), StreamField::RawArguments(restorer));
            } else if !initial.is_empty() && initial != "{}" {
                let mut restorer = replacements.json_restorer();
                let emitted = restorer.push(initial);
                *arguments = ToolArguments::json(emitted);
                fields.insert((index, None), StreamField::JsonArguments(restorer));
            }
        }
        _ => {
            restore.block(block.into())?;
        }
    }
    Ok(())
}

fn restore_event(
    event: &mut StreamEvent,
    fields: &mut StreamFields,
    replacements: &ReplacementMap,
) -> Result<bool, Error> {
    match event {
        StreamEvent::BlockStart { index, block } => {
            restore_block_start(block, *index, fields, replacements)?;
        }
        StreamEvent::MessageStart { extensions, .. }
        | StreamEvent::BlockMetadata { extensions, .. }
        | StreamEvent::ResponseMetadata { extensions } => {
            restoring(replacements).extensions(extensions)?;
        }
        StreamEvent::ServiceTier { service_tier } => {
            restoring(replacements).enum_text(service_tier)?;
        }
        StreamEvent::UsageUpdate { usage } | StreamEvent::Usage { usage } => {
            restoring(replacements).extensions(&mut usage.extensions)?;
        }
        StreamEvent::Citations { citations } => {
            restoring(replacements).citations(citations)?;
        }
        StreamEvent::Error { error } => {
            restoring(replacements).api_error(error)?;
        }
        StreamEvent::BlockDelta {
            index,
            delta: BlockDelta::Redacted,
        } => {
            // Discard any partial markers still held for this reasoning block.
            let range = (*index, None)..=(*index, Some(u32::MAX));
            fields.extract_if(range, |_, _| true).for_each(drop);
        }
        StreamEvent::BlockDelta {
            delta: BlockDelta::Annotation(annotation),
            ..
        } => {
            restoring(replacements).annotation(&mut annotation.source, &mut annotation.fields)?;
        }
        StreamEvent::BlockDelta {
            delta: BlockDelta::Native { json, .. },
            ..
        } => {
            restoring(replacements).json_value(json)?;
        }
        StreamEvent::BlockDelta { index, delta } => {
            let part = if let BlockDelta::SummaryPart {
                index, extensions, ..
            } = delta
            {
                restoring(replacements).extensions(extensions)?;
                Some(*index)
            } else {
                None
            };
            let Some(kind) = StreamFieldKind::of_delta(delta) else {
                return Ok(true);
            };
            let field = fields.entry((*index, part)).or_insert_with(|| match kind {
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
                    Ok(part.is_some() || !text.is_empty())
                }
                (StreamField::JsonText(restorer), BlockDelta::Text(text))
                | (StreamField::JsonArguments(restorer), BlockDelta::ToolArguments(text)) => {
                    *text = restorer.push(text);
                    Ok(part.is_some() || !text.is_empty())
                }
                (
                    StreamField::Text(_, restorer),
                    BlockDelta::Text(text)
                    | BlockDelta::Refusal(text)
                    | BlockDelta::Reasoning(text)
                    | BlockDelta::SummaryPart { text, .. },
                )
                | (StreamField::RawArguments(restorer), BlockDelta::ToolArguments(text)) => {
                    *text = restorer.push(text);
                    Ok(part.is_some() || !text.is_empty())
                }
                _ => Ok(true),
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
        let mut fields = StreamFields::new();
        while let Some(item) = events.next().await {
            let mut event = item?;
            let terminal_error = matches!(event, StreamEvent::Error { .. });
            if matches!(
                event,
                StreamEvent::MessageStart { .. }
                    | StreamEvent::MessageStop { .. }
                    | StreamEvent::Error { .. }
            ) {
                for ((index, _), field) in std::mem::take(&mut fields) {
                    if let Some(tail) = field.finish(index) {
                        yield tail;
                    }
                }
            } else if let StreamEvent::BlockStart { index, .. } | StreamEvent::BlockStop { index } = &event {
                let range = (*index, None)..=(*index, Some(u32::MAX));
                for (_, field) in fields.extract_if(range, |_, _| true) {
                    if let Some(tail) = field.finish(*index) {
                        yield tail;
                    }
                }
            }
            if restore_event(&mut event, &mut fields, &replacements).map_err(|error| stream_error(&error))? {
                yield event;
            }
            if terminal_error {
                return;
            }
        }
        for ((index, _), field) in fields {
            if let Some(tail) = field.finish(index) {
                yield tail;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use crate::transport::HttpTranscoder as _;
    use futures_util::FutureExt;
    use mpx_model::{
        AudioBlock, AudioFormat, BlobReference, FileBlock, FileStore, ImageBlock, ImageDetail,
        Message, OutputFormat, OutputFormatKind, Protocol, ReasoningDisplay, ReasoningEffort,
        ReasoningParams, Role, ToolMetadata, ToolName, ToolOutput, ToolResultBlock,
    };

    use super::*;
    use mpx_redact::Matcher;

    fn replacement() -> Replacement {
        Replacement::marker("SECRET").unwrap()
    }

    fn assert_blocked(request: &ModelRequest, pattern: &str, case: &str) {
        let layer = RedactionLayer::new(Rules::new([(Matcher::literal(pattern), replacement())]));
        let mut request = http::Request::new(request.clone());
        let Err(error) = mask_request(&layer, &mut request) else {
            panic!("{case}: expected redaction to reject the request");
        };
        let error = error
            .downcast_ref::<ServiceError>()
            .unwrap_or_else(|| panic!("{case}: unexpected error type: {error}"));
        match error {
            ServiceError::Api { error, .. } => {
                assert_eq!(error.code.as_deref(), Some("redaction_blocked"), "{case}");
            }
            _ => panic!("{case}: expected API service error, got {error}"),
        }
    }

    fn request_with_block(block: Block) -> ModelRequest {
        let mut message = Message::user("hello");
        message.push(block);
        ModelRequest::new("model", [message])
    }

    #[test]
    fn immutable_labels_and_controls_reject_redaction() {
        let mut message = Message::user("hello");
        message.role = EnumToken::with_text(Role::User, "secret_role");
        assert_blocked(
            &ModelRequest::new("model", [message]),
            "secret_role",
            "unknown role label",
        );

        let mut message = Message::user("hello");
        message.role = EnumToken::with_text(Role::User, "human");
        assert_blocked(
            &ModelRequest::new("model", [message]),
            "user",
            "canonical role",
        );

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.reasoning = Some(
            ReasoningParams::builder()
                .effort(EnumToken::<ReasoningEffort>::unknown("secret_effort"))
                .build(),
        );
        assert_blocked(&request, "secret_effort", "unknown reasoning effort");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.reasoning = Some(
            ReasoningParams::builder()
                .effort(EnumToken::with_text(ReasoningEffort::High, "alias"))
                .build(),
        );
        assert_blocked(&request, "high", "canonical reasoning effort");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.reasoning = Some(
            ReasoningParams::builder()
                .summary(EnumToken::<ReasoningDisplay>::unknown("secret_summary"))
                .build(),
        );
        assert_blocked(&request, "secret_summary", "unknown reasoning summary");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.reasoning = Some(
            ReasoningParams::builder()
                .summary(EnumToken::with_text(ReasoningDisplay::Concise, "alias"))
                .build(),
        );
        assert_blocked(&request, "concise", "canonical reasoning summary");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.sampling.stop_sequences.push("secret_stop".into());
        assert_blocked(&request, "secret_stop", "stop sequence");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.output_format = Some(
            OutputFormat::builder()
                .kind(EnumToken::<OutputFormatKind>::unknown("secret_format"))
                .build(),
        );
        assert_blocked(&request, "secret_format", "unknown output format");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.output_format = Some(
            OutputFormat::builder()
                .kind(EnumToken::with_text(OutputFormatKind::JsonSchema, "alias"))
                .build(),
        );
        assert_blocked(&request, "json_schema", "canonical output format");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.output_format = Some(
            OutputFormat::builder()
                .kind(OutputFormatKind::JsonSchema)
                .name("secret_schema")
                .build(),
        );
        assert_blocked(&request, "secret_schema", "output schema name");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers each immutable media and format field in one table"
    )]
    fn immutable_media_and_format_fields_reject_redaction() {
        let image = |source, detail| {
            request_with_block(Block::Image(ImageBlock {
                source,
                detail,
                extensions: Extensions::new(),
            }))
        };
        let audio = |source, format| {
            request_with_block(Block::Audio(AudioBlock {
                source,
                format,
                extensions: Extensions::new(),
            }))
        };
        let file = |source| {
            request_with_block(Block::File(FileBlock {
                source,
                filename: None,
                extensions: Extensions::new(),
            }))
        };

        assert_blocked(
            &image(
                MediaSource::Url {
                    url: "https://example.test/secret_media".into(),
                    media_type: None,
                },
                None,
            ),
            "secret_media",
            "media URL",
        );
        assert_blocked(
            &image(
                MediaSource::Url {
                    url: "https://example.test/image".into(),
                    media_type: Some("image/secret_mime".into()),
                },
                None,
            ),
            "secret_mime",
            "URL media type",
        );
        assert_blocked(
            &file(MediaSource::Base64 {
                media_type: "image/secret_mime".into(),
                data: "".into(),
            }),
            "secret_mime",
            "base64 media type",
        );
        assert_blocked(
            &file(MediaSource::File {
                file_id: "secret_file".into(),
                media_type: None,
                owner: Some(FileStore::OpenAi),
            }),
            "secret_file",
            "file ID",
        );
        assert_blocked(
            &file(MediaSource::File {
                file_id: "file-ok".into(),
                media_type: Some("application/secret_mime".into()),
                owner: Some(FileStore::OpenAi),
            }),
            "secret_mime",
            "file media type",
        );
        assert_blocked(
            &file(MediaSource::blob(
                BlobReference::builder()
                    .digest("secret_digest")
                    .media_type("text/plain")
                    .build(),
            )),
            "secret_digest",
            "blob digest",
        );
        assert_blocked(
            &file(MediaSource::blob(
                BlobReference::builder()
                    .uri("archive/secret_uri")
                    .media_type("text/plain")
                    .build(),
            )),
            "secret_uri",
            "blob URI",
        );
        assert_blocked(
            &file(MediaSource::blob(
                BlobReference::builder()
                    .media_type("text/secret_mime")
                    .build(),
            )),
            "secret_mime",
            "blob media type",
        );
        assert_blocked(
            &image(
                MediaSource::url("https://example.test/image.png"),
                Some(EnumToken::<ImageDetail>::unknown("secret_detail")),
            ),
            "secret_detail",
            "unknown image detail",
        );
        assert_blocked(
            &image(
                MediaSource::url("https://example.test/image.png"),
                Some(EnumToken::with_text(ImageDetail::High, "alias")),
            ),
            "high",
            "canonical image detail",
        );
        assert_blocked(
            &audio(
                MediaSource::url("https://example.test/audio.wav"),
                Some(EnumToken::<AudioFormat>::unknown("secret_audio")),
            ),
            "secret_audio",
            "unknown audio format",
        );
        assert_blocked(
            &audio(
                MediaSource::url("https://example.test/audio.mp3"),
                Some(EnumToken::with_text(AudioFormat::Mp3, "alias")),
            ),
            "mp3",
            "canonical audio format",
        );
    }

    #[test]
    fn unqualified_tool_identifiers_and_native_choices_reject_redaction() {
        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.tools = vec![Tool::Function {
            name: "secret_tool".into(),
            description: None,
            parameters: serde_json::json!({}),
            strict: None,
            defer_loading: None,
            metadata: None,
            extensions: Extensions::new(),
        }]
        .into();
        assert_blocked(&request, "secret_tool", "unqualified function tool");

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.tools = vec![Tool::Custom {
            name: "secret_tool".into(),
            description: None,
            format: None,
            extensions: Extensions::new(),
        }]
        .into();
        assert_blocked(&request, "secret_tool", "unqualified custom tool");

        assert_blocked(
            &request_with_block(Block::tool_call("call", ToolName::new("secret_tool"), "{}")),
            "secret_tool",
            "unqualified tool call",
        );

        let mut result = ToolResultBlock::new("call", ToolOutput::text("ok"));
        result.name = Some("secret_tool".into());
        assert_blocked(
            &request_with_block(Block::ToolResult(result)),
            "secret_tool",
            "unqualified tool result",
        );

        let choices = [
            (ToolChoice::Named("secret_tool".into()), "named tool choice"),
            (
                ToolChoice::NamedCustom("secret_tool".into()),
                "named custom tool choice",
            ),
            (
                ToolChoice::AllowedFunctions {
                    names: vec!["secret_tool".into()],
                    required: false,
                },
                "allowed tool choice",
            ),
        ];
        for (choice, case) in choices {
            let mut request = ModelRequest::new("model", [Message::user("hello")]);
            request.tool_choice = Some(choice.into());
            assert_blocked(&request, "secret_tool", case);
        }

        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.tool_choice = Some(EnumToken::<ToolChoice>::unknown("secret_choice"));
        assert_blocked(&request, "secret_choice", "unknown standalone tool choice");

        for (protocol, json, case) in [
            (
                Protocol::Responses,
                serde_json::json!({"type": "function", "name": "secret_tool"}),
                "unqualified Responses selection",
            ),
            (
                Protocol::Responses,
                serde_json::json!({
                    "type": "allowed_tools",
                    "tools": [{"type": "function", "name": "secret_tool"}]
                }),
                "unqualified Responses allowed tool",
            ),
            (
                Protocol::Messages,
                serde_json::json!({
                    "type": "function",
                    "namespace": "tools",
                    "name": "secret_tool"
                }),
                "non-Responses native selection",
            ),
        ] {
            let mut request = ModelRequest::new("model", [Message::user("hello")]);
            request.tool_choice = Some(ToolChoice::Native { protocol, json }.into());
            assert_blocked(&request, "secret_tool", case);
        }
    }

    #[test]
    fn masks_namespaced_custom_selection_and_mutable_structured_fields() {
        let layer = RedactionLayer::new(Rules::new([
            (Matcher::literal("secret_ns"), replacement()),
            (Matcher::literal("secret_tool"), replacement()),
            (Matcher::literal("secret_file"), replacement()),
            (Matcher::literal("secret_schema"), replacement()),
        ]));
        let mut file = FileBlock::url("https://example.test/file");
        file.filename = Some("secret_file".into());
        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.messages[0].push(Block::File(file));
        request.output_format = Some(
            OutputFormat::builder()
                .kind(OutputFormatKind::JsonSchema)
                .schema(serde_json::json!({"title": "secret_schema"}))
                .build(),
        );
        request.tool_choice = Some(
            ToolChoice::Native {
                protocol: Protocol::Responses,
                json: serde_json::json!({
                    "type": "custom",
                    "namespace": "secret_ns",
                    "name": "secret_tool"
                }),
            }
            .into(),
        );
        let mut request = http::Request::new(request);
        mask_request(&layer, &mut request).unwrap();
        let body = request.body();
        assert!(
            body.messages[0]
                .content
                .iter()
                .find_map(Block::as_file)
                .and_then(|file| file.filename.as_deref())
                .is_some_and(|filename| filename != "secret_file" && !filename.is_empty())
        );
        assert!(
            body.output_format
                .as_ref()
                .and_then(|format| format.schema.as_ref())
                .is_some_and(|schema| schema["title"] != "secret_schema")
        );
        let Some(ToolChoice::Native { json, .. }) = body.tool_choice() else {
            panic!("expected native tool choice");
        };
        assert_ne!(json["namespace"], "secret_ns");
        assert_ne!(json["name"], "secret_tool");
    }

    #[test]
    fn masks_namespaced_tool_identifiers_in_the_responses_request() {
        let transcoder = mpx_codec::Transcoder::default();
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
            let mut request = transcoder.decode_http_request(request).unwrap();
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

            let encoded = transcoder
                .encode_http_request(&request, Protocol::Responses)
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

    #[test]
    fn masks_structured_tool_metadata() {
        let layer = RedactionLayer::new(Rules::new([(Matcher::literal("private"), replacement())]));
        let metadata = ToolMetadata::builder()
            .title("private title")
            .output_schema(serde_json::json!({
                "schema_key": "private output schema",
                "private_schema_key": "private schema key"
            }))
            .annotations(serde_json::json!({"note": "private annotation"}))
            .mcp_server("private server")
            .identifier("private identifier")
            .build();
        let mut request = ModelRequest::new("model", [Message::user("hello")]);
        request.tools = vec![Tool::Function {
            name: "safe_tool".into(),
            description: None,
            parameters: serde_json::json!({}),
            strict: None,
            defer_loading: None,
            metadata: Some(Box::new(metadata)),
            extensions: Extensions::new(),
        }]
        .into();
        let mut request = http::Request::new(request);
        mask_request(&layer, &mut request).unwrap();

        let metadata = request.body().tools[0].metadata().unwrap();
        for value in [
            metadata.title.as_deref(),
            metadata.mcp_server.as_deref(),
            metadata.identifier.as_deref(),
        ] {
            assert!(
                value.is_some_and(|value| value.starts_with("{{SECRET_")),
                "metadata value was not masked: {value:?}"
            );
        }
        let output_schema = metadata.output_schema.as_ref().unwrap();
        assert!(
            output_schema["private_schema_key"]
                .as_str()
                .is_some_and(|value| value.starts_with("{{SECRET_"))
        );
        assert!(
            output_schema["schema_key"]
                .as_str()
                .is_some_and(|value| value.starts_with("{{SECRET_"))
        );
        let annotations = metadata.annotations.as_ref().unwrap();
        assert!(
            annotations["note"]
                .as_str()
                .is_some_and(|value| value.starts_with("{{SECRET_"))
        );
    }

    #[test]
    fn restores_completed_citations_and_api_errors() {
        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let marker = redactor.mask("private").unwrap().into_owned();
        let replacements = redactor.finish();

        let response = mpx_model::ModelResponse::builder()
            .citations([mpx_model::Citation::builder()
                .uri(format!("https://example.test/{marker}"))
                .title(marker.clone())
                .cited_text(marker.clone())
                .extensions(Extensions::from_wire_fields(
                    Protocol::Responses,
                    [("label", marker.as_str())],
                ))
                .build()])
            .build();
        let response = http::Response::new(crate::ResponseBody::Model(
            ModelResponseBody::Complete(response),
        ));
        let response = restore_response(response, replacements.clone(), false).unwrap();
        let crate::ResponseBody::Model(ModelResponseBody::Complete(response)) = response.body()
        else {
            panic!("expected a complete response");
        };
        let citation = &response.citations[0];
        assert_eq!(
            citation.uri.as_deref(),
            Some("https://example.test/private")
        );
        assert_eq!(citation.title.as_deref(), Some("private"));
        assert_eq!(citation.cited_text.as_deref(), Some("private"));
        assert_eq!(
            citation.extensions.wire_field(Protocol::Responses, "label"),
            Some(&Value::from("private"))
        );

        let error = ApiError::builder()
            .kind(ApiErrorKind::InvalidRequest)
            .message(format!("rejected {marker}"))
            .code(marker.clone())
            .param(marker.clone())
            .request_id(marker.clone())
            .build();
        let response =
            http::Response::new(crate::ResponseBody::Model(ModelResponseBody::Error(error)));
        let response = restore_response(response, replacements, false).unwrap();
        let crate::ResponseBody::Model(ModelResponseBody::Error(error)) = response.body() else {
            panic!("expected an error response");
        };
        assert_eq!(error.message, "rejected private");
        assert_eq!(error.code.as_deref(), Some("private"));
        assert_eq!(error.param.as_deref(), Some("private"));
        assert_eq!(error.request_id.as_deref(), Some(marker.as_str()));
    }

    #[tokio::test]
    async fn restores_streamed_citations_and_errors() {
        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let marker = redactor.mask("private").unwrap().into_owned();
        let replacements = redactor.finish();
        let events = EventStream::from_events(vec![
            StreamEvent::Citations {
                citations: vec![
                    mpx_model::Citation::builder()
                        .title(marker.clone())
                        .cited_text(marker.clone())
                        .build(),
                ],
            },
            StreamEvent::Error {
                error: Box::new(
                    ApiError::builder()
                        .kind(ApiErrorKind::Upstream)
                        .message(format!("failed on {marker}"))
                        .code(marker.clone())
                        .param(marker.clone())
                        .request_id(marker.clone())
                        .build(),
                ),
            },
        ]);
        let restored = restore_stream(replacements, events)
            .into_events()
            .await
            .unwrap();
        let [
            StreamEvent::Citations { citations },
            StreamEvent::Error { error },
        ] = restored.as_slice()
        else {
            panic!("expected citations followed by an error, got {restored:?}");
        };
        assert_eq!(citations[0].title.as_deref(), Some("private"));
        assert_eq!(citations[0].cited_text.as_deref(), Some("private"));
        assert_eq!(error.message, "failed on private");
        assert_eq!(error.code.as_deref(), Some("private"));
        assert_eq!(error.param.as_deref(), Some("private"));
        assert_eq!(error.request_id.as_deref(), Some(marker.as_str()));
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
                block: Block::text(format!("opening {}", &first[..first_split])),
            },
            StreamEvent::BlockStart {
                index: 2,
                block: Block::refusal(&second[..second_split]),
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
        let actual = restore_stream(replacements, events)
            .into_events()
            .await
            .unwrap();
        assert_eq!(
            actual,
            [
                StreamEvent::BlockStart {
                    index: 1,
                    block: Block::text("opening ")
                },
                StreamEvent::BlockStart {
                    index: 2,
                    block: Block::refusal(""),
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
                block: Block::text(" "),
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
                    block: Block::text(format!("plain {marker}")),
                });
            } else {
                events.push(StreamEvent::MessageStop {
                    stop_reason: mpx_model::StopReason::EndTurn.into(),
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
                        block: Block::Text(part),
                    } => block0.push_str(part.text()),
                    StreamEvent::BlockDelta {
                        index: 0,
                        delta: BlockDelta::Text(text),
                    } => {
                        block0_deltas += 1;
                        block0.push_str(text);
                    }
                    StreamEvent::BlockStart {
                        index: 1,
                        block: Block::Text(part),
                    } => block1.push_str(part.text()),
                    StreamEvent::BlockDelta {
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

    #[test]
    fn restores_annotation_and_summary_metadata_on_block_start() {
        use mpx_model::{Protocol, ReasoningSummary, TextAnnotation, TextBlock};

        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let marker = redactor.mask("private").unwrap().into_owned();
        let replacements = redactor.finish();
        let blocks = |value: &str| {
            [
                Block::Text({
                    let mut part = TextBlock::default();
                    let mut citation = TextAnnotation::new(
                        Protocol::Responses,
                        mpx_model::AnnotationSource::Url(value.into()),
                    );
                    citation.fields.insert("title".into(), Value::from(value));
                    part.set_annotations(vec![citation]).unwrap();
                    part
                }),
                Block::Reasoning(mpx_model::ReasoningBlock::new(
                    String::new(),
                    vec![ReasoningSummary {
                        text: "summary".into(),
                        extensions: Extensions::from_wire_fields(
                            Protocol::Responses,
                            [("tag", value)],
                        ),
                    }],
                )),
            ]
        };
        for (mut block, expected) in blocks(&marker).into_iter().zip(blocks("private")) {
            restore_block_start(&mut block, 0, &mut BTreeMap::new(), &replacements).unwrap();
            assert_eq!(block, expected);
        }
    }

    #[tokio::test]
    async fn restores_interleaved_summary_parts_independently() {
        let rules = Rules::new([(Matcher::literal("private"), replacement())]);
        let mut redactor = Redactor::new(&rules);
        let marker = redactor.mask("private").unwrap().into_owned();
        let replacements = redactor.finish();
        let (first, last) = marker.split_at(marker.len() / 2);
        let part = |index, text: &str| StreamEvent::BlockDelta {
            index: 0,
            delta: TextKind::SummaryPart(index).delta(text.to_owned()),
        };
        let events = EventStream::from_events(vec![
            StreamEvent::BlockStart {
                index: 0,
                block: Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
            },
            part(0, first),
            part(1, first),
            part(0, last),
            part(1, last),
            part(2, ""),
            StreamEvent::BlockStop { index: 0 },
        ]);
        let result = restore_stream(replacements, events)
            .into_events()
            .await
            .unwrap()
            .into_iter()
            .collect::<mpx_model::ResponseAccumulator>()
            .into_partial();
        let (_, parts) = result.content[0].as_reasoning().unwrap().content().parts();
        assert_eq!(
            parts.iter().map(|p| p.text.as_str()).collect::<Vec<_>>(),
            ["private", "private", ""]
        );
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
                block: Block::Reasoning(mpx_model::ReasoningBlock::new(String::new(), Vec::new())),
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
                delta: BlockDelta::SummaryPart {
                    extensions: Extensions::new(),
                    index: 0,
                    text: format!("sum {marker}"),
                },
            },
            StreamEvent::BlockStop { index: 0 },
        ]);
        let actual = restore_stream(replacements, events)
            .into_events()
            .await
            .unwrap();
        let mut reasoning = String::new();
        let mut summary = String::new();
        for event in &actual {
            match event {
                StreamEvent::BlockDelta {
                    delta: BlockDelta::Reasoning(text),
                    ..
                } => reasoning.push_str(text),
                StreamEvent::BlockDelta {
                    delta: BlockDelta::SummaryPart { text, .. },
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
            yield Ok(StreamEvent::BlockStart { index: 1, block: Block::text("safe {{SECRET_") });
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
                block: Block::text("safe ")
            }
        );
        assert!(restored.next().now_or_never().is_none());
    }
}
