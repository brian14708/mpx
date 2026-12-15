use std::str::FromStr;
use std::{borrow::Cow, fmt};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};

/// A typed setting or a label supplied by a protocol.
///
/// [`Self::value`] returns the recognized meaning. [`Self::original_text`]
/// returns a label retained for replay, including unknown spellings.
/// Constructing a token from a typed value leaves spelling to the provider.
///
/// ```
/// use mpx_model::{AudioFormat, EnumToken};
///
/// let client = EnumToken::<AudioFormat>::parse_text("mpeg");
/// assert!(client.is(AudioFormat::Mp3));
/// assert_eq!(client.original_text(), Some("mpeg"));
///
/// let setting = EnumToken::from(AudioFormat::Mp3);
/// assert_eq!(setting.original_text(), None);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EnumToken<T> {
    value: Option<T>,
    #[serde(skip_serializing_if = "Spelling::is_canonical")]
    text: Spelling,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum Spelling {
    Supplied(Cow<'static, str>),
    Canonical(Cow<'static, str>),
}

impl Spelling {
    const fn is_canonical(&self) -> bool {
        matches!(self, Self::Canonical(_))
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for EnumToken<T>
where
    Self: From<T>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(bound(deserialize = "T: Deserialize<'de>"))]
        struct Fields<T> {
            #[serde(deserialize_with = "Deserialize::deserialize")]
            value: Option<T>,
            #[serde(default, deserialize_with = "crate::json::present_value")]
            text: Option<Cow<'static, str>>,
        }

        struct TokenVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for TokenVisitor<T>
        where
            EnumToken<T>: From<T>,
        {
            type Value = EnumToken<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with a value and optional original text")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                let Fields { value, text } = Fields::deserialize(MapAccessDeserializer::new(map))?;
                match (value, text) {
                    (value, Some(text)) => Ok(EnumToken::from_parsed(value, text)),
                    (Some(value), None) => Ok(EnumToken::from(value)),
                    (None, None) => Err(serde::de::Error::missing_field("text")),
                }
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
        f.write_str(self.text())
    }
}

impl<T> EnumToken<T> {
    /// Parse a shared vocabulary. A canonical label needs no separate copy.
    /// Aliases and unknown values retain their original spelling.
    #[must_use]
    pub fn parse_text<'a>(text: impl Into<Cow<'a, str>>) -> Self
    where
        T: FromStr,
        Self: From<T>,
    {
        let text = text.into();
        let Ok(value) = text.parse::<T>() else {
            return Self::unknown(text.into_owned());
        };
        let mut token = Self::from(value);
        if token.text() != text {
            token.text = Spelling::Supplied(Cow::Owned(text.into_owned()));
        }
        token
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

    /// Edit a recognized value, discarding the saved spelling if it changes.
    /// Unknown tokens are left untouched and return `None`.
    pub fn edit_value<R>(&mut self, edit: impl FnOnce(&mut T) -> R) -> Option<R>
    where
        T: Clone + PartialEq,
        Self: From<T>,
    {
        let value = self.value.as_mut()?;
        let original = (!self.text.is_canonical()).then(|| value.clone());
        let result = edit(value);
        if original.as_ref() != Some(value) {
            *self = Self::from(self.value.take()?);
        }
        Some(result)
    }

    /// Tests whether the token has the specified recognized value.
    #[must_use]
    pub fn is(&self, value: T) -> bool
    where
        T: PartialEq,
    {
        self.value == Some(value)
    }

    /// The label as supplied, or the canonical name for a typed token.
    #[must_use]
    pub fn text(&self) -> &str {
        match &self.text {
            Spelling::Supplied(text) | Spelling::Canonical(text) => text,
        }
    }

    /// A separately retained label for native replay, if present.
    #[must_use]
    pub fn original_text(&self) -> Option<&str> {
        match &self.text {
            Spelling::Supplied(text) => Some(text),
            Spelling::Canonical(_) => None,
        }
    }

    /// Consumes the token and returns its recognized value, if any.
    #[must_use]
    pub fn into_value(self) -> Option<T> {
        self.value
    }

    pub(crate) fn canonical(value: T, text: impl Into<Cow<'static, str>>) -> Self {
        Self {
            value: Some(value),
            text: Spelling::Canonical(text.into()),
        }
    }

    /// Keeps a provider spelling alongside its optional interpreted value.
    #[must_use]
    pub fn from_parsed(value: Option<T>, text: impl Into<Cow<'static, str>>) -> Self {
        Self {
            value,
            text: Spelling::Supplied(text.into()),
        }
    }

    /// Updates the interpreted value when other wire data changes its meaning.
    #[must_use]
    pub fn with_value(mut self, value: T) -> Self
    where
        Self: From<T>,
    {
        if self.text.is_canonical() {
            return Self::from(value);
        }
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
        Self::canonical(value, text)
    }
}

// Only shared vocabularies can interpret a label without a source protocol.
macro_rules! shared_vocabulary {
    ($($ty:ty),+ $(,)?) => {$(
        impl From<String> for EnumToken<$ty> {
            fn from(text: String) -> Self {
                Self::parse_text(text)
            }
        }

        impl From<&str> for EnumToken<$ty> {
            fn from(text: &str) -> Self {
                Self::parse_text(text)
            }
        }
    )+};
}

shared_vocabulary!(
    crate::AudioFormat,
    crate::ImageDetail,
    crate::Modality,
    crate::OutputFormatKind,
    crate::Role,
    crate::ServiceTier,
);

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::{AudioFormat, EnumToken, ReasoningEffort, ReasoningParams};

    #[test]
    fn parsing_keeps_wire_aliases_and_unrecognized_text() {
        let audio = EnumToken::<AudioFormat>::parse_text("mpeg");
        assert!(audio.is(AudioFormat::Mp3));
        assert_eq!(audio.text(), "mpeg");

        let unknown = EnumToken::<AudioFormat>::parse_text("ogg_opus");
        assert_eq!(unknown.value(), None);
        assert_eq!(unknown.text(), "ogg_opus");
    }

    #[test]
    fn editing_refreshes_labels_and_keeps_unchanged_aliases() {
        use ReasoningEffort::{High, Max};

        let mut token = EnumToken::with_text(Max, "ultra");
        token.edit_value(|value| *value = Max);
        assert_eq!(token.original_text(), Some("ultra"));
        token.edit_value(|value| *value = High);
        assert_eq!(token, EnumToken::from(High));
        assert_eq!(token.original_text(), None);

        let mut unknown = EnumToken::<ReasoningEffort>::unknown("future");
        assert_eq!(unknown.edit_value(|value| *value = Max), None);
        assert_eq!(unknown.original_text(), Some("future"));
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
    fn decoding_requires_a_value_field_and_text_for_unknown_tokens() {
        for invalid in [
            json!("max"),
            json!(["max", "max"]),
            json!({"text":"max"}),
            json!({"value":null}),
            json!({"value":"max","text":null}),
            json!({"value":"future","text":"future"}),
        ] {
            assert!(
                serde_json::from_value::<EnumToken<ReasoningEffort>>(invalid.clone()).is_err(),
                "{invalid}"
            );
        }
    }
}
