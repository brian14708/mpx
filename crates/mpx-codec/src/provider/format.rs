//! Structured output guarantees and protocols with a flat format object.

use crate::extensions::WireFields as _;
use serde_json::Value;

use crate::{CodecContext, Error, Result};
use mpx_model::{
    DiagnosticKind, EnumToken, Extensions, OutputFormat, OutputFormatKind, Protocol,
    capability::RouteCapabilities,
};

/// A route can guarantee schema adherence without a separate wire switch.
/// A best-effort translation must still satisfy an explicit requirement.
pub(super) fn check_output(
    format: &OutputFormat,
    target: Protocol,
    route: Option<&RouteCapabilities>,
    cx: &CodecContext,
) -> Result<()> {
    let native = cx.preserves_native(target);
    let carries_strict = match target {
        Protocol::ChatCompletions => format.kind.is(OutputFormatKind::JsonSchema),
        Protocol::Responses => true,
        Protocol::Messages => native,
        Protocol::GenerateContent | Protocol::Interactions => false,
    };
    if native && carries_strict && route.is_none() {
        return Ok(());
    }
    if format.strict == Some(true) {
        if !format.kind.is(OutputFormatKind::JsonSchema)
            || !matches!(format.schema, Some(Value::Object(_) | Value::Bool(_)))
        {
            return Err(Error::invalid_request(
                target,
                "output_format.strict requires a JSON schema",
            ));
        }
        if !carries_strict && !route.is_some_and(|route| route.strict_output) {
            return Err(Error::invalid_request(
                target,
                "output_format.strict requires a route that guarantees schema adherence",
            ));
        }
    }
    if !carries_strict {
        if format.strict == Some(false) {
            cx.diagnose(
                DiagnosticKind::Dropped,
                target,
                "output_format.strict",
                "the destination cannot explicitly disable strict schema adherence",
            )?;
        }
        if format.name.is_some()
            && format.kind.is(OutputFormatKind::JsonSchema)
            && format
                .schema
                .as_ref()
                .is_some_and(|schema| !schema.is_null())
        {
            cx.report_lossless(
                DiagnosticKind::Dropped,
                target,
                "output_format.name",
                "the destination uses the schema without a name",
            );
        }
    }
    Ok(())
}

pub(crate) fn decode_flat_output_format(protocol: Protocol, value: Value) -> Option<OutputFormat> {
    let Value::Object(mut map) = value else {
        return None;
    };
    let kind = crate::json::take_str(&mut map, "type")
        .map_or_else(|| OutputFormatKind::Text.into(), EnumToken::parse_text);
    Some(
        OutputFormat::builder()
            .kind(kind)
            .maybe_schema(map.remove("schema"))
            .maybe_name(crate::json::take_string(&mut map, "name"))
            .maybe_strict(crate::json::take_bool(&mut map, "strict"))
            .extensions(Extensions::from_wire(protocol, map))
            .build(),
    )
}

/// Restores a flat format object, using the typed kind for translated or edited formats.
pub(crate) fn encode_flat_output_format(
    format: &OutputFormat,
    protocol: Protocol,
    cx: &CodecContext,
    path: &str,
) -> Result<serde_json::Map<String, Value>> {
    let mut map = format.extensions.wire_fields_for(protocol, cx, path)?;
    let kind = format
        .kind
        .value()
        .map_or_else(|| format.kind.text(), |kind| <&str>::from(kind));
    map.insert("type".to_owned(), Value::String(kind.to_owned()));
    if let Some(schema) = &format.schema {
        map.insert("schema".to_owned(), schema.clone());
    }
    if let Some(name) = &format.name {
        map.insert("name".to_owned(), Value::String(name.clone()));
    }
    if let Some(strict) = format.strict {
        map.insert("strict".to_owned(), Value::Bool(strict));
    }
    Ok(map)
}
