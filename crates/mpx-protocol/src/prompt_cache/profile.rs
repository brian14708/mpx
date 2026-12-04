use http::Uri;
use serde_json::{Map, Value, json};

use crate::{AutomaticCache, Lifetime, Protocol};

/// Provider contract for the cache controls of a generation endpoint.
///
/// Supply the source and destination profiles independently through
/// [`crate::RequestContext`] when routing to a provider-specific deployment.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PromptCacheProfile {
    /// An unverified endpoint. Cache controls are opaque on this route.
    Unknown,
    /// Direct Anthropic Messages.
    Anthropic,
    /// Direct `OpenAI` Chat Completions or Responses.
    OpenAi,
    /// An `OpenAI`-compatible deployment independently verified to accept modern cache controls.
    OpenAiDeployment {
        /// Whether Responses renders top-level instructions after cacheable input.
        late_instructions: bool,
        /// Whether Chat Completions accepts marks on message objects as well as parts.
        chat_message_breakpoints: bool,
    },
    /// Moonshot's Kimi endpoints.
    Kimi,
    /// Alibaba Model Studio's Qwen4-compatible generation endpoints.
    Alibaba,
    /// `OpenRouter` pinned to a Claude route with inline cache controls.
    OpenRouterClaude,
    /// `OpenRouter` pinned to an `OpenAI` route with native cache controls.
    OpenRouterOpenAi,
    /// `OpenRouter` pinned to a Gemini route with managed cached context.
    OpenRouterGemini,
}

impl PromptCacheProfile {
    /// Uses the direct provider contract for a recognized upstream authority.
    #[must_use]
    pub fn for_upstream(uri: &Uri) -> Self {
        if uri.scheme_str() != Some("https") || uri.port_u16().is_some_and(|port| port != 443) {
            return Self::Unknown;
        }
        match uri.host() {
            Some("api.openai.com") => Self::OpenAi,
            Some("api.anthropic.com") => Self::Anthropic,
            Some("api.moonshot.ai" | "api.moonshot.cn") => Self::Kimi,
            _ => Self::Unknown,
        }
    }

    /// Default cache contract for an endpoint used without external routing.
    #[must_use]
    pub const fn for_protocol(protocol: Protocol) -> Self {
        match protocol {
            Protocol::Messages => Self::Anthropic,
            Protocol::ChatCompletions | Protocol::Responses => Self::OpenAi,
            _ => Self::Unknown,
        }
    }

    pub(crate) fn supports_breakpoints(self, protocol: Protocol, model: &str) -> bool {
        self.contract(protocol, model).mark_default().is_some()
    }

    pub(crate) fn prefers_responses_input_instructions(self, model: &str) -> bool {
        match self {
            // Use the model's input layout on relays without assuming that
            // they accept any explicit cache controls.
            Self::Unknown => gpt_version(model) >= Some((6, 2)),
            _ => self
                .contract(Protocol::Responses, model)
                .late_instructions(),
        }
    }

    pub(super) fn contract(self, protocol: Protocol, model: &str) -> Contract {
        use Protocol::{ChatCompletions as Chat, Messages, Responses};
        match (self, protocol) {
            (Self::Anthropic, Messages) => Contract::Claude,
            (Self::OpenRouterClaude, Chat) => Contract::RouterClaude,
            (Self::OpenRouterGemini, Chat) => Contract::RouterGemini,
            (Self::OpenAi | Self::OpenRouterOpenAi, Chat | Responses) => {
                let version = gpt_version(model);
                if version >= Some((5, 6)) {
                    Contract::OpenAi {
                        message_marks: false,
                        extended_options: protocol == Responses || self == Self::OpenRouterOpenAi,
                        late_instructions: protocol == Responses && version >= Some((6, 2)),
                        text_only: self == Self::OpenRouterOpenAi,
                    }
                } else {
                    Contract::Implicit
                }
            }
            (
                Self::OpenAiDeployment {
                    late_instructions,
                    chat_message_breakpoints,
                },
                Chat | Responses,
            ) => Contract::OpenAi {
                message_marks: protocol == Chat && chat_message_breakpoints,
                extended_options: protocol == Responses,
                late_instructions: protocol == Responses && late_instructions,
                text_only: false,
            },
            (Self::Kimi, Messages) => Contract::Kimi { messages: true },
            (Self::Kimi, Chat | Responses) => Contract::Kimi { messages: false },
            (Self::Alibaba, Chat | Responses | Messages) => Contract::Alibaba(protocol),
            _ => Contract::Unknown,
        }
    }
}

fn gpt_version(model: &str) -> Option<(u32, u32)> {
    let (family, version) = model.rsplit('/').next()?.split_once('-')?;
    if !family.eq_ignore_ascii_case("gpt") {
        return None;
    }
    let version = version.split('-').next()?;
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    Some((major.parse().ok()?, minor.parse().ok()?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Contract {
    Unknown,
    Implicit,
    Claude,
    OpenAi {
        message_marks: bool,
        extended_options: bool,
        late_instructions: bool,
        text_only: bool,
    },
    Kimi {
        messages: bool,
    },
    Alibaba(Protocol),
    RouterClaude,
    RouterGemini,
}

pub(super) const CONTROL: &str = "cache_control";
pub(super) const MARK: &str = "prompt_cache_breakpoint";
pub(super) const OPTIONS: &str = "prompt_cache_options";

// A missing TTL, an unsupported TTL, and a supported override are distinct.
#[allow(clippy::option_option)]
impl Contract {
    pub(super) const fn late_instructions(self) -> bool {
        matches!(
            self,
            Self::OpenAi {
                late_instructions: true,
                ..
            }
        )
    }

    pub(super) const fn option_key(self) -> &'static str {
        match self {
            Self::Claude | Self::Kimi { messages: true } | Self::Alibaba(Protocol::Messages) => {
                CONTROL
            }
            _ => OPTIONS,
        }
    }

    pub(super) const fn mark_key(self) -> &'static str {
        match self {
            Self::Claude
            | Self::RouterClaude
            | Self::RouterGemini
            | Self::Alibaba(Protocol::Messages) => CONTROL,
            _ => MARK,
        }
    }

    pub(super) fn mark_default(self) -> Option<Lifetime> {
        match self {
            Self::Claude | Self::RouterClaude | Self::Alibaba(_) => Some(idle(300)),
            Self::OpenAi { .. } => Some(minimum(1800)),
            Self::RouterGemini => Some(Lifetime::Fixed(300.try_into().expect("nonzero"))),
            _ => None,
        }
    }

    pub(super) fn decode_options(self, raw: &Value, marks: bool) -> Option<AutomaticCache> {
        let control = raw.as_object()?;
        let ttl = self.options_ttl(control.get("ttl"))?;
        match self {
            Self::Claude => (ephemeral(control) && only(control, &["type", "ttl"]))
                .then_some(AutomaticCache::LastEligible { lifetime: ttl }),
            Self::Kimi { messages: true } => (ephemeral(control)
                && only(control, &["type", "ttl"]))
            .then_some(AutomaticCache::ProviderManaged { lifetime: ttl }),
            Self::Kimi { messages: false } => (implicit(control)
                && only(control, &["mode", "ttl"]))
            .then_some(AutomaticCache::ProviderManaged { lifetime: ttl }),
            Self::OpenAi { .. } if only(control, &["mode", "ttl"]) => match control.get("mode") {
                Some(mode) if mode == "explicit" => Some(AutomaticCache::Off),
                _ if implicit(control) => Some(AutomaticCache::LastEligible { lifetime: ttl }),
                _ => None,
            },
            Self::Alibaba(Protocol::Messages) => (ephemeral(control)
                && only(control, &["type", "ttl"]))
            .then_some(AutomaticCache::LastEligible { lifetime: ttl }),
            Self::Alibaba(protocol) if only(control, &["mode", "ttl"]) => {
                match control.get("mode") {
                    Some(mode)
                        if mode == "explicit" && (marks || protocol == Protocol::Responses) =>
                    {
                        Some(AutomaticCache::Off)
                    }
                    Some(mode) if mode == "implicit" => {
                        Some(AutomaticCache::LastEligible { lifetime: ttl })
                    }
                    None if protocol == Protocol::Responses => {
                        Some(AutomaticCache::LastEligible { lifetime: ttl })
                    }
                    None if marks => Some(AutomaticCache::Off),
                    None => Some(AutomaticCache::ProviderManaged { lifetime: None }),
                    Some(mode) if mode == "explicit" => {
                        Some(AutomaticCache::ProviderManaged { lifetime: None })
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn default_options(self, marks: bool) -> Option<AutomaticCache> {
        match self {
            Self::Kimi { .. } => Some(AutomaticCache::ProviderManaged {
                lifetime: Some(idle(300)),
            }),
            Self::Alibaba(Protocol::Responses) if marks => Some(AutomaticCache::LastEligible {
                lifetime: self.mark_default(),
            }),
            // On these Alibaba routes, manual marks turn off implicit caching.
            Self::Alibaba(_) if marks => Some(AutomaticCache::Off),
            Self::OpenAi { .. } if marks => Some(AutomaticCache::LastEligible {
                lifetime: self.mark_default(),
            }),
            _ => None,
        }
    }

    // None means an unknown value. Some(None) means the route owns the lifetime.
    pub(super) fn decode_mark(
        self,
        key: &str,
        raw: &Value,
        default: Option<Lifetime>,
    ) -> Option<Option<Lifetime>> {
        let fields = raw.as_object()?;
        let legacy = key == CONTROL;
        let supported = match self {
            Self::Claude | Self::RouterClaude | Self::RouterGemini => legacy,
            Self::OpenAi { .. } => !legacy,
            Self::Alibaba(protocol) => {
                protocol == Protocol::ChatCompletions || legacy == (protocol == Protocol::Messages)
            }
            _ => false,
        };
        if !supported
            || !only(fields, &[if legacy { "type" } else { "mode" }, "ttl"])
            || if legacy {
                !ephemeral(fields)
            } else {
                match fields.get("mode") {
                    None => !matches!(self, Self::OpenAi { .. }),
                    Some(mode) => mode != "explicit",
                }
            }
        {
            return None;
        }
        match fields.get("ttl") {
            Some(_)
                if matches!(
                    self,
                    Self::Alibaba(Protocol::ChatCompletions | Protocol::Responses)
                ) && !legacy =>
            {
                None
            }
            Some(value) if self == Self::Alibaba(Protocol::ChatCompletions) => {
                self.ttl(Some(value)).map(|_| default)
            }
            None => Some(default.or_else(|| self.mark_default())),
            Some(value) => self.ttl(Some(value)),
        }
    }

    pub(super) fn ttl(self, value: Option<&Value>) -> Option<Option<Lifetime>> {
        self.parse_ttl(match value {
            Some(value) => Some(value.as_str()?),
            None => None,
        })
    }

    fn parse_ttl(self, value: Option<&str>) -> Option<Option<Lifetime>> {
        let default = match self {
            Self::Kimi { .. } => Some(idle(300)),
            _ => self.mark_default(),
        };
        let Some(value) = value else {
            return Some(default);
        };
        match (self, value) {
            (Self::Claude | Self::Kimi { .. } | Self::Alibaba(_) | Self::RouterClaude, "5m") => {
                Some(Some(idle(300)))
            }
            (Self::Claude | Self::Kimi { .. } | Self::Alibaba(_) | Self::RouterClaude, "1h") => {
                Some(Some(idle(3600)))
            }
            (Self::OpenAi { .. }, "30m") => Some(Some(minimum(1800))),
            (Self::OpenAi { .. }, "12h") => Some(Some(minimum(43200))),
            _ => None,
        }
    }

    pub(super) fn options_ttl(self, value: Option<&Value>) -> Option<Option<Lifetime>> {
        self.parse_options_ttl(match value {
            Some(value) => Some(value.as_str()?),
            None => None,
        })
    }

    fn parse_options_ttl(self, value: Option<&str>) -> Option<Option<Lifetime>> {
        if matches!(
            self,
            Self::OpenAi {
                extended_options: false,
                ..
            }
        ) && value == Some("12h")
        {
            return None;
        }
        self.parse_ttl(value)
    }

    pub(super) fn encode_options_ttl(
        self,
        lifetime: Option<Lifetime>,
    ) -> Option<Option<&'static str>> {
        let ttl = self.encode_ttl(lifetime)?;
        self.parse_options_ttl(ttl).map(|_| ttl)
    }

    pub(super) fn encode_ttl(self, lifetime: Option<Lifetime>) -> Option<Option<&'static str>> {
        self.encode_inherited_ttl(lifetime, self.parse_ttl(None))
    }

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
            .find(|ttl| self.parse_ttl(Some(ttl)) == Some(Some(lifetime)))
            .map(Some)
    }

    pub(super) const fn has_shared_mark_ttl(self) -> bool {
        matches!(
            self,
            Self::Alibaba(Protocol::ChatCompletions | Protocol::Responses)
        )
    }

    pub(super) fn encode_mark(self, ttl: Option<&str>) -> Value {
        control_value(self.mark_key(), "explicit", ttl)
    }

    pub(super) fn automatic_value(self, mode: &str, ttl: Option<&str>) -> Value {
        control_value(self.option_key(), mode, ttl)
    }
}

fn control_value(key: &str, mode: &str, ttl: Option<&str>) -> Value {
    let (field, selector) = if key == CONTROL {
        ("type", "ephemeral")
    } else {
        ("mode", mode)
    };
    let mut value = Map::from_iter([(field.to_owned(), json!(selector))]);
    if let Some(ttl) = ttl {
        value.insert("ttl".into(), json!(ttl));
    }
    Value::Object(value)
}

fn only(fields: &Map<String, Value>, allowed: &[&str]) -> bool {
    fields.keys().all(|key| allowed.contains(&key.as_str()))
}

fn ephemeral(fields: &Map<String, Value>) -> bool {
    fields.get("type").is_some_and(|value| value == "ephemeral")
}

fn implicit(fields: &Map<String, Value>) -> bool {
    fields.get("mode").is_none_or(|value| value == "implicit")
}

pub(super) fn idle(seconds: u64) -> Lifetime {
    Lifetime::IdleTimeout(seconds.try_into().expect("nonzero"))
}

fn minimum(seconds: u64) -> Lifetime {
    Lifetime::Minimum(seconds.try_into().expect("nonzero"))
}
