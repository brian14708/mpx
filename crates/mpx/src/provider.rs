use std::{env, str::FromStr};

use http::{HeaderName, HeaderValue, Uri, header::AUTHORIZATION};
use mpx_model::Protocol;
use mpx_tower::{BoxError, Upstream};

use crate::invalid;

#[derive(Clone, Copy, Debug)]
enum Provider {
    Anthropic,
    OpenAi,
    Gemini,
}

impl Provider {
    const fn for_protocol(protocol: Protocol) -> Self {
        match protocol {
            Protocol::Messages => Self::Anthropic,
            Protocol::GenerateContent | Protocol::Interactions => Self::Gemini,
            _ => Self::OpenAi,
        }
    }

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

pub(crate) const fn client_catalog_provider(protocol: Protocol) -> &'static str {
    match Provider::for_protocol(protocol) {
        Provider::Gemini => "google",
        provider => provider.name(),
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
            || (Provider::for_protocol(native), None, None),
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

    pub(crate) fn catalog_provider(&self) -> Option<&'static str> {
        match catalog_origin(self.provider, &self.upstream.base_uri)? {
            CatalogOrigin::Known(id) | CatalogOrigin::Reference(id) => Some(id),
        }
    }
}

pub(crate) enum CatalogOrigin {
    Known(&'static str),
    Reference(&'static str),
}

/// Custom endpoints use `OpenRouter` listings as a reference for capabilities and prices.
/// A provider mismatch on a recognized host leaves the catalog unresolved.
pub(crate) fn catalog_origin(provider: &str, uri: &Uri) -> Option<CatalogOrigin> {
    let host = uri.host()?;
    if host.eq_ignore_ascii_case("openrouter.ai") {
        return Some(CatalogOrigin::Known("openrouter"));
    }
    for (domain, expected, catalog_id) in [
        ("api.anthropic.com", "anthropic", "anthropic"),
        ("api.openai.com", "openai", "openai"),
        ("generativelanguage.googleapis.com", "gemini", "google"),
    ] {
        if host.eq_ignore_ascii_case(domain) {
            return (provider == expected).then_some(CatalogOrigin::Known(catalog_id));
        }
    }
    matches!(uri.scheme_str(), Some("http" | "https"))
        .then_some(CatalogOrigin::Reference("openrouter"))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_selector_parses_all_supported_providers_and_rejects_invalid_inputs() {
        for (input, expected_provider, expected_protocol, expected_model) in [
            (
                "anthropic/claude-sonnet-4-6",
                "anthropic",
                Protocol::Messages,
                "claude-sonnet-4-6",
            ),
            ("openai/gpt-5.4", "openai", Protocol::Responses, "gpt-5.4"),
            (
                "openai-chat/gpt-4o",
                "openai",
                Protocol::ChatCompletions,
                "gpt-4o",
            ),
            (
                "gemini/gemini-2.5-pro",
                "gemini",
                Protocol::Interactions,
                "gemini-2.5-pro",
            ),
            (
                "gemini-content/gemini-2.5-flash",
                "gemini",
                Protocol::GenerateContent,
                "gemini-2.5-flash",
            ),
        ] {
            let selector: ModelSelector = input.parse().unwrap();
            assert_eq!(selector.provider.name(), expected_provider);
            assert_eq!(selector.protocol, expected_protocol);
            assert_eq!(selector.model, expected_model);
        }

        for invalid_input in [
            "no-slash",
            "openai/",
            "openai/gpt 5",
            "openai/gpt\t5",
            "unknown/model",
            "/model",
        ] {
            assert!(
                invalid_input.parse::<ModelSelector>().is_err(),
                "expected {invalid_input:?} to fail"
            );
        }
    }

    #[test]
    fn base_path_strips_trailing_slashes_and_version_suffixes() {
        assert_eq!(base_path("/", false), "");
        assert_eq!(base_path("/v1", false), "");
        assert_eq!(base_path("/v1/", false), "");
        assert_eq!(base_path("/proxy/v1/", false), "/proxy");
        assert_eq!(base_path("/v1beta", false), "/v1beta");
        assert_eq!(base_path("/v1beta/", true), "");
        assert_eq!(base_path("/proxy/v1beta/", true), "/proxy");
        assert_eq!(base_path("/proxy/v1beta/", false), "/proxy/v1beta");
        assert_eq!(base_path("/custom/path/", true), "/custom/path");
    }

    #[test]
    fn base_uri_normalizes_valid_urls_and_rejects_unsafe_ones() {
        assert_eq!(
            base_uri("https://api.openai.com/v1/", Provider::OpenAi)
                .unwrap()
                .to_string(),
            "https://api.openai.com/"
        );
        assert_eq!(
            base_uri("http://127.0.0.1:8080/proxy/v1beta/", Provider::Gemini)
                .unwrap()
                .to_string(),
            "http://127.0.0.1:8080/proxy"
        );
        assert_eq!(
            base_uri("https://api.example.com/v1beta/", Provider::Anthropic)
                .unwrap()
                .to_string(),
            "https://api.example.com/v1beta"
        );

        for invalid_url in [
            "ftp://example.com",
            "/relative/path",
            "https://user:pass@api.openai.com/v1",
            "https://api.openai.com/v1?foo=bar",
            "https://api.openai.com/v1#frag",
            "not a uri",
        ] {
            assert!(
                base_uri(invalid_url, Provider::OpenAi).is_err(),
                "expected {invalid_url:?} to be rejected"
            );
        }
    }

    #[test]
    fn target_resolve_configures_passthrough_translation_and_credentials() {
        // Cargo always populates CARGO_PKG_NAME during tests.
        let key_env = "CARGO_PKG_NAME";
        let expected_key = env::var(key_env).unwrap();

        let passthrough = Target::resolve(
            Protocol::Messages,
            None,
            Some("https://anthropic.example/v1/".into()),
            Some(key_env.into()),
        )
        .unwrap();
        assert_eq!(passthrough.provider, "anthropic");
        assert_eq!(passthrough.model, None);
        assert_eq!(passthrough.key_env, key_env);
        assert_eq!(passthrough.credential.0, "x-api-key");
        assert_eq!(passthrough.credential.1.to_str().unwrap(), expected_key);
        assert!(passthrough.credential.1.is_sensitive());

        let translated = Target::resolve(
            Protocol::Messages,
            Some("openai/gpt-5.4".parse().unwrap()),
            Some("https://openai.example/prefix/v1".into()),
            Some(key_env.into()),
        )
        .unwrap();
        assert_eq!(translated.provider, "openai");
        assert_eq!(translated.catalog_provider(), Some("openrouter"));
        assert_eq!(
            translated.upstream.base_uri,
            "https://openai.example/prefix"
        );
        assert_eq!(translated.model.as_deref(), Some("gpt-5.4"));
        assert_eq!(translated.credential.0, AUTHORIZATION);
        assert_eq!(
            translated.credential.1.to_str().unwrap(),
            format!("Bearer {expected_key}")
        );

        let mut translated = translated;
        translated.upstream.base_uri = Provider::OpenAi.base().parse().unwrap();
        assert_eq!(translated.catalog_provider(), Some("openai"));
        translated.upstream.base_uri = "https://OpenRouter.ai/api".parse().unwrap();
        assert_eq!(translated.catalog_provider(), Some("openrouter"));
        translated.upstream.base_uri = Provider::Anthropic.base().parse().unwrap();
        assert_eq!(translated.catalog_provider(), None);
        assert!(translated.credential.1.is_sensitive());

        let gemini = Target::resolve(
            Protocol::GenerateContent,
            None,
            Some("https://gemini.example/v1beta".into()),
            Some(key_env.into()),
        )
        .unwrap();
        assert_eq!(gemini.provider, "gemini");
        assert_eq!(gemini.catalog_provider(), Some("openrouter"));
        assert_eq!(gemini.credential.0, "x-goog-api-key");
        assert_eq!(gemini.credential.1.to_str().unwrap(), expected_key);

        let missing = Target::resolve(
            Protocol::Responses,
            None,
            Some("https://openai.example".into()),
            Some("MPX_TEST_UNSET_API_KEY_ENV".into()),
        );
        assert!(missing.is_err());
    }
}
