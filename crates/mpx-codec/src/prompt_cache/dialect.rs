use serde_json::{Map, Value, json};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use mpx_model::Protocol;
use mpx_model::prompt_cache::{AutomaticCache, Lifetime};

pub(super) const CACHE_CONTROL: &str = "cache_control";
pub(super) const PROMPT_CACHE_BREAKPOINT: &str = "prompt_cache_breakpoint";
pub(super) const PROMPT_CACHE_OPTIONS: &str = "prompt_cache_options";

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum CacheMode {
    Explicit,
    Implicit,
}

/// Cache-control syntax used by a supported generation protocol.
///
/// Model identity is checked before translation, so the dialect depends
/// only on the protocol family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheDialect {
    Unsupported,
    AnthropicMessages,
    OpenAiChatCompletions,
    OpenAiResponses,
}

impl CacheDialect {
    pub(super) const fn from_protocol(protocol: Protocol) -> Self {
        match protocol {
            Protocol::Messages => Self::AnthropicMessages,
            Protocol::ChatCompletions => Self::OpenAiChatCompletions,
            Protocol::Responses => Self::OpenAiResponses,
            _ => Self::Unsupported,
        }
    }

    pub(super) const fn supports_breakpoints(self) -> bool {
        !matches!(self, Self::Unsupported)
    }

    pub(super) const fn options_field(self) -> &'static str {
        if matches!(self, Self::AnthropicMessages) {
            CACHE_CONTROL
        } else {
            PROMPT_CACHE_OPTIONS
        }
    }

    pub(super) const fn breakpoint_field(self) -> &'static str {
        if matches!(self, Self::AnthropicMessages) {
            CACHE_CONTROL
        } else {
            PROMPT_CACHE_BREAKPOINT
        }
    }

    pub(super) fn default_lifetime(self) -> Option<Lifetime> {
        match self {
            Self::AnthropicMessages => Some(idle_lifetime(300)),
            Self::OpenAiChatCompletions | Self::OpenAiResponses => Some(minimum_lifetime(1_800)),
            Self::Unsupported => None,
        }
    }

    pub(super) fn decode_automatic(self, raw: &Value) -> Option<AutomaticCache> {
        let fields = raw.as_object()?;
        let lifetime = self.automatic_ttl(fields.get("ttl"))?;
        match self {
            Self::AnthropicMessages => (is_ephemeral(fields) && has_only(fields, &["type", "ttl"]))
                .then_some(AutomaticCache::LastEligible { lifetime }),
            Self::OpenAiChatCompletions | Self::OpenAiResponses
                if has_only(fields, &["mode", "ttl"]) =>
            {
                match fields.get("mode") {
                    Some(mode)
                        if mode
                            .as_str()
                            .and_then(|value| value.parse::<CacheMode>().ok())
                            == Some(CacheMode::Explicit) =>
                    {
                        Some(AutomaticCache::Off)
                    }
                    _ if is_implicit(fields) => Some(AutomaticCache::LastEligible { lifetime }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn infer_automatic(self, has_breakpoint: bool) -> Option<AutomaticCache> {
        match (self, has_breakpoint) {
            (Self::OpenAiChatCompletions | Self::OpenAiResponses, true) => {
                Some(AutomaticCache::LastEligible {
                    lifetime: self.default_lifetime(),
                })
            }
            _ => None,
        }
    }

    /// Returns `None` for an invalid value and `Some(None)` when the route owns
    /// the lifetime.
    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn decode_breakpoint(
        self,
        field: &str,
        raw: &Value,
        inherited: Option<Lifetime>,
    ) -> Option<Option<Lifetime>> {
        let fields = raw.as_object()?;
        let anthropic = field == CACHE_CONTROL;
        let supported = match self {
            Self::AnthropicMessages => anthropic,
            Self::OpenAiChatCompletions | Self::OpenAiResponses => !anthropic,
            Self::Unsupported => false,
        };
        if !supported
            || !has_only(fields, &[if anthropic { "type" } else { "mode" }, "ttl"])
            || if anthropic {
                !is_ephemeral(fields)
            } else {
                fields.get("mode").is_some_and(|mode| {
                    mode.as_str()
                        .and_then(|value| value.parse::<CacheMode>().ok())
                        != Some(CacheMode::Explicit)
                })
            }
        {
            return None;
        }
        fields.get("ttl").map_or_else(
            || Some(inherited.or_else(|| self.default_lifetime())),
            |value| self.breakpoint_ttl(Some(value)),
        )
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn breakpoint_ttl(self, value: Option<&Value>) -> Option<Option<Lifetime>> {
        self.decode_ttl(match value {
            Some(value) => Some(value.as_str()?),
            None => None,
        })
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn automatic_ttl(self, value: Option<&Value>) -> Option<Option<Lifetime>> {
        self.decode_automatic_ttl(match value {
            Some(value) => Some(value.as_str()?),
            None => None,
        })
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    fn decode_ttl(self, value: Option<&str>) -> Option<Option<Lifetime>> {
        let Some(value) = value else {
            return Some(self.default_lifetime());
        };
        match (self, value) {
            (Self::AnthropicMessages, "5m") => Some(Some(idle_lifetime(300))),
            (Self::AnthropicMessages, "1h") => Some(Some(idle_lifetime(3_600))),
            (Self::OpenAiChatCompletions | Self::OpenAiResponses, "30m") => {
                Some(Some(minimum_lifetime(1_800)))
            }
            (Self::OpenAiResponses, "12h") => Some(Some(minimum_lifetime(43_200))),
            _ => None,
        }
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    fn decode_automatic_ttl(self, value: Option<&str>) -> Option<Option<Lifetime>> {
        if matches!(self, Self::OpenAiChatCompletions) && value == Some("12h") {
            return None;
        }
        self.decode_ttl(value)
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn encode_automatic_ttl(
        self,
        lifetime: Option<Lifetime>,
    ) -> Option<Option<&'static str>> {
        let ttl = self.encode_breakpoint_ttl(lifetime)?;
        self.decode_automatic_ttl(ttl).map(|_| ttl)
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn encode_breakpoint_ttl(
        self,
        lifetime: Option<Lifetime>,
    ) -> Option<Option<&'static str>> {
        self.encode_inherited_ttl(lifetime, self.decode_ttl(None))
    }

    #[expect(
        clippy::option_option,
        reason = "outer `None` reports invalid syntax and inner `None` inherits the route lifetime"
    )]
    pub(super) fn encode_inherited_ttl(
        self,
        lifetime: Option<Lifetime>,
        inherited: Option<Option<Lifetime>>,
    ) -> Option<Option<&'static str>> {
        let Some(lifetime) = lifetime else {
            return Some(None);
        };
        if inherited == Some(Some(lifetime)) {
            return Some(None);
        }
        ["5m", "1h", "30m", "12h"]
            .into_iter()
            .find(|ttl| self.decode_ttl(Some(ttl)) == Some(Some(lifetime)))
            .map(Some)
    }

    pub(super) fn encode_breakpoint(self, ttl: Option<&str>) -> Value {
        self.cache_value(CacheMode::Explicit, ttl)
    }

    pub(super) fn encode_automatic(self, mode: CacheMode, ttl: Option<&str>) -> Value {
        self.cache_value(mode, ttl)
    }

    fn cache_value(self, mode: CacheMode, ttl: Option<&str>) -> Value {
        let (selector, value) = if self == Self::AnthropicMessages {
            ("type", "ephemeral")
        } else {
            ("mode", mode.as_ref())
        };
        let mut object = Map::from_iter([(selector.to_owned(), json!(value))]);
        if let Some(ttl) = ttl {
            object.insert("ttl".to_owned(), json!(ttl));
        }
        Value::Object(object)
    }
}

fn has_only(fields: &Map<String, Value>, allowed: &[&str]) -> bool {
    fields.keys().all(|key| allowed.contains(&key.as_str()))
}

fn is_ephemeral(fields: &Map<String, Value>) -> bool {
    fields.get("type").is_some_and(|value| value == "ephemeral")
}

fn is_implicit(fields: &Map<String, Value>) -> bool {
    fields.get("mode").is_none_or(|value| {
        value
            .as_str()
            .and_then(|value| value.parse::<CacheMode>().ok())
            == Some(CacheMode::Implicit)
    })
}

pub(super) fn idle_lifetime(seconds: u64) -> Lifetime {
    Lifetime::IdleTimeout(seconds.try_into().expect("nonzero"))
}

fn minimum_lifetime(seconds: u64) -> Lifetime {
    Lifetime::Minimum(seconds.try_into().expect("nonzero"))
}
