use std::{env, str::FromStr};

use http::{HeaderName, HeaderValue, Uri, header::AUTHORIZATION};
use mpx_protocol::{BoxError, Protocol};
use mpx_tower::Upstream;

use crate::invalid;

#[derive(Clone, Copy, Debug)]
enum Provider {
    Anthropic,
    OpenAi,
    Gemini,
}

impl Provider {
    const fn base(self) -> &'static str {
        match self {
            Self::Anthropic => "https://api.anthropic.com",
            Self::OpenAi => "https://api.openai.com",
            Self::Gemini => "https://generativelanguage.googleapis.com",
        }
    }

    const fn base_env(self) -> &'static [&'static str] {
        match self {
            Self::Anthropic => &["ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"],
            Self::OpenAi => &["OPENAI_BASE_URL", "OPENAI_API_BASE"],
            Self::Gemini => &["GEMINI_API_BASE"],
        }
    }

    const fn key_env(self) -> &'static str {
        match self {
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Gemini => "gemini",
        }
    }

    fn credential(self, key_env: &str) -> Result<(HeaderName, HeaderValue), BoxError> {
        let key = env::var(key_env)
            .ok()
            .filter(|key| !key.trim().is_empty())
            .ok_or_else(|| invalid(format!("set {key_env} to the upstream API key")))?;
        let (name, mut value) = match self {
            Self::Anthropic => (
                HeaderName::from_static("x-api-key"),
                HeaderValue::from_str(&key)?,
            ),
            Self::OpenAi => (
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {key}"))?,
            ),
            Self::Gemini => (
                HeaderName::from_static("x-goog-api-key"),
                HeaderValue::from_str(&key)?,
            ),
        };
        value.set_sensitive(true);
        Ok((name, value))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ModelSelector {
    provider: Provider,
    protocol: Protocol,
    model: String,
}

impl FromStr for ModelSelector {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (selector, model) = value.split_once('/').ok_or("expected SELECTOR/MODEL")?;
        if model.is_empty() || model.chars().any(char::is_whitespace) {
            return Err("expected a nonempty model ID without spaces");
        }
        let (provider, protocol) = match selector {
            "anthropic" => (Provider::Anthropic, Protocol::Messages),
            "openai" => (Provider::OpenAi, Protocol::Responses),
            "openai-chat" => (Provider::OpenAi, Protocol::ChatCompletions),
            "gemini" => (Provider::Gemini, Protocol::Interactions),
            "gemini-content" => (Provider::Gemini, Protocol::GenerateContent),
            _ => return Err("expected anthropic, openai, openai-chat, gemini, or gemini-content"),
        };
        Ok(Self {
            provider,
            protocol,
            model: model.to_owned(),
        })
    }
}

pub(crate) struct Target {
    pub(crate) upstream: Upstream,
    pub(crate) provider: &'static str,
    pub(crate) model: Option<String>,
    pub(crate) key_env: String,
    pub(crate) credential: (HeaderName, HeaderValue),
}

impl Target {
    pub(crate) fn resolve(
        native: Protocol,
        model: Option<ModelSelector>,
        base: Option<String>,
        key_env: Option<String>,
    ) -> Result<Self, BoxError> {
        let (provider, protocol, model) = model.map_or_else(
            || {
                let provider = match native {
                    Protocol::Messages => Provider::Anthropic,
                    Protocol::GenerateContent | Protocol::Interactions => Provider::Gemini,
                    _ => Provider::OpenAi,
                };
                (provider, None, None)
            },
            |selection| {
                (
                    selection.provider,
                    Some(selection.protocol),
                    Some(selection.model),
                )
            },
        );
        let base = base.or_else(|| {
            provider
                .base_env()
                .iter()
                .find_map(|name| env::var(name).ok().filter(|value| !value.trim().is_empty()))
        });
        let base = base.as_deref().unwrap_or_else(|| provider.base());
        let base_uri = base_uri(base, provider)?;
        let key_env = key_env.unwrap_or_else(|| provider.key_env().to_owned());
        let credential = provider.credential(&key_env)?;
        Ok(Self {
            upstream: match protocol {
                Some(protocol) => Upstream::new(protocol, base_uri),
                None => Upstream::passthrough(base_uri),
            },
            provider: provider.name(),
            model,
            key_env,
            credential,
        })
    }
}

fn base_uri(base: &str, provider: Provider) -> Result<Uri, BoxError> {
    let parsed: Uri = base
        .parse()
        .map_err(|_| invalid("upstream must be an absolute HTTP(S) base URL"))?;
    if !matches!(parsed.scheme_str(), Some("http" | "https"))
        || parsed
            .authority()
            .is_none_or(|authority| authority.as_str().contains('@'))
        || parsed.query().is_some()
        || base.contains('#')
    {
        return Err(invalid(
            "upstream must be an absolute HTTP(S) base URL without credentials, a query, or a fragment",
        ));
    }
    let prefix = base_path(parsed.path(), matches!(provider, Provider::Gemini));
    let path = if prefix.is_empty() { "/" } else { prefix };
    let mut parts = parsed.clone().into_parts();
    parts.path_and_query = Some(path.parse()?);
    Ok(Uri::from_parts(parts)?)
}

pub(crate) fn base_path(path: &str, strip_v1beta: bool) -> &str {
    let path = path.trim_end_matches('/');
    path.strip_suffix("/v1")
        .or_else(|| strip_v1beta.then(|| path.strip_suffix("/v1beta")).flatten())
        .unwrap_or(path)
}
