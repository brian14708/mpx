use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};

/// An original protocol token and its recognized meaning, when known.
///
/// The serialized object always contains `value` and `text`. An unknown token
/// has a null `value`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EnumToken<T> {
    value: Option<T>,
    text: Cow<'static, str>,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for EnumToken<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(bound(deserialize = "T: Deserialize<'de>"))]
        struct Fields<T> {
            #[serde(deserialize_with = "Deserialize::deserialize")]
            value: Option<T>,
            text: Cow<'static, str>,
        }

        struct TokenVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for TokenVisitor<T> {
            type Value = EnumToken<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with value and text fields")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                let Fields { value, text } = Fields::deserialize(MapAccessDeserializer::new(map))?;
                Ok(EnumToken { value, text })
            }
        }

        deserializer.deserialize_struct(
            "EnumToken",
            &["value", "text"],
            TokenVisitor(std::marker::PhantomData),
        )
    }
}

impl<T> fmt::Display for EnumToken<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl<T> EnumToken<T> {
    /// Parses the enum value from text and preserves the input spelling.
    #[must_use]
    pub fn parse_text(text: impl Into<Cow<'static, str>>) -> Self
    where
        T: FromStr,
    {
        let text = text.into();
        Self::from_parsed(text.parse().ok(), text)
    }

    /// Stores a recognized value and its original text.
    pub fn with_text(value: T, text: impl Into<Cow<'static, str>>) -> Self {
        Self::from_parsed(Some(value), text)
    }

    /// Stores a token that has no recognized value.
    pub fn unknown(text: impl Into<Cow<'static, str>>) -> Self {
        Self::from_parsed(None, text)
    }

    /// Returns the recognized value, if any.
    #[must_use]
    pub const fn value(&self) -> Option<&T> {
        self.value.as_ref()
    }

    /// Returns mutable access to the recognized value, if any.
    #[must_use]
    pub const fn value_mut(&mut self) -> Option<&mut T> {
        self.value.as_mut()
    }

    /// Tests whether the token has the specified recognized value.
    #[must_use]
    pub fn is(&self, value: T) -> bool
    where
        T: PartialEq,
    {
        self.value == Some(value)
    }

    /// Returns the original token text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Consumes the token and returns its recognized value, if any.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn into_value(self) -> Option<T> {
        self.value
    }

    /// Consumes the token and returns its recognized value and original text.
    pub(crate) fn into_parts(self) -> (Option<T>, Cow<'static, str>) {
        (self.value, self.text)
    }

    pub(crate) fn from_parsed(value: Option<T>, text: impl Into<Cow<'static, str>>) -> Self {
        Self {
            value,
            text: text.into(),
        }
    }

    /// Updates the interpreted value when other wire data changes its meaning.
    pub(crate) fn with_value(mut self, value: T) -> Self {
        self.value = Some(value);
        self
    }
}

impl<T: Default> Default for EnumToken<T>
where
    Self: From<T>,
{
    fn default() -> Self {
        T::default().into()
    }
}

impl<T> From<T> for EnumToken<T>
where
    &'static str: for<'a> From<&'a T>,
{
    fn from(value: T) -> Self {
        let text = <&'static str>::from(&value);
        Self::with_text(value, text)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::{
        AudioFormat, EnumToken, ReasoningEffort, ReasoningParams,
        prompt_cache::PromptCacheRetention,
    };

    #[test]
    fn parsing_keeps_wire_aliases_and_unrecognized_text() {
        let audio = EnumToken::<AudioFormat>::parse_text("mpeg");
        assert!(audio.is(AudioFormat::Mp3));
        assert_eq!(audio.text(), "mpeg");

        let retention = EnumToken::<PromptCacheRetention>::parse_text("120m".to_owned());
        assert!(retention.is(PromptCacheRetention::Seconds(7200)));
        assert_eq!(retention.text(), "120m");

        let overflow = EnumToken::<PromptCacheRetention>::parse_text("18446744073709551615h");
        assert_eq!(overflow.value(), None);
        assert_eq!(overflow.text(), "18446744073709551615h");
    }

    #[test]
    fn unknown_value_is_distinct_from_an_absent_field() {
        let default = ReasoningParams::default();
        assert_eq!(default.effort(), None);
        assert_eq!(serde_json::to_value(default).unwrap(), json!({}));
        let reasoning = ReasoningParams::builder()
            .effort(EnumToken::unknown("future"))
            .build();
        assert_eq!(reasoning.effort(), None);
        assert!(!reasoning.effort.as_ref().unwrap().is(ReasoningEffort::Max));
        let encoded = json!({"effort":{"value":null,"text":"future"}});
        assert_eq!(serde_json::to_value(&reasoning).unwrap(), encoded);
        assert_eq!(
            serde_json::from_value::<ReasoningParams>(encoded).unwrap(),
            reasoning
        );
    }

    #[test]
    fn decoding_requires_an_object_with_both_fields() {
        for invalid in [
            json!("max"),
            json!(["max", "max"]),
            json!({"text":"max"}),
            json!({"value":"max"}),
            json!({"value":"future","text":"future"}),
        ] {
            assert!(
                serde_json::from_value::<EnumToken<ReasoningEffort>>(invalid.clone()).is_err(),
                "{invalid}"
            );
        }
    }
}
