use std::{
    net::{Ipv4Addr, Ipv6Addr},
    ops::Range,
    sync::LazyLock,
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use memchr::{memchr, memchr_iter, memchr2, memchr3, memmem};
use regex::Regex;

use crate::{
    Matcher, Replacement,
    replacement_template::{bounded, joins_value},
};

/// A built-in detector category included in [`crate::Rules::builtin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BuiltinKind {
    /// Email addresses (including quoted local parts, Unicode, and IP literals).
    Email,
    /// IPv4 and IPv6 addresses.
    Ip,
    /// Passwords embedded in HTTP(S)/FTP URLs (`scheme://user:pass@host`).
    UrlPassword,
    /// Usernames in home directory paths, `user@host` shell commands, and `username:` labels.
    Username,
    /// Hostnames in `user@host` shell commands and `hostname:` labels.
    Hostname,
    /// Common provider API key formats (such as `OpenAI`, `GitHub`, AWS, and Stripe).
    ApiKey,
    /// JSON Web Tokens with a valid JSON header containing `"alg"` and a JSON object payload.
    Jwt,
}

impl BuiltinKind {
    /// All built-in detector kinds in canonical order.
    pub const ALL: [Self; 7] = [
        Self::Email,
        Self::Ip,
        Self::UrlPassword,
        Self::Username,
        Self::Hostname,
        Self::ApiKey,
        Self::Jwt,
    ];
}

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("built-in detector regex must compile")
}

static EMAIL: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r#"(?x)
    (?:[\pL\pN\pM_%+-]+(?:\.[\pL\pN\pM_%+-]+)*|"(?:[^"\\\r\n]|\\[^\r\n])*")
    @(?:(?:[\pL\pN](?:[\pL\pN\pM-]*[\pL\pN\pM])?\.)+[\pL\pM]{2,63}
      |\[(?:(?i:IPv6):[A-Fa-f0-9:.]+|[0-9.]+)\])"#,
    )
});
static IPV4: LazyLock<Regex> = LazyLock::new(|| compile(r"[0-9]{1,3}(?:\.[0-9]{1,3}){3}"));
static IPV6: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?:[A-Fa-f0-9]{1,4}:[A-Fa-f0-9]{0,4}:|::)[A-Fa-f0-9.:]*(?:%[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)?",
    )
});
static API_KEY: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?x)
      sk-[A-Za-z0-9_-]{20,}
    | [A-Za-z0-9]{2,4}_sk_[A-Za-z0-9_-]{16,}
    | ark-[A-Za-z0-9_-]{16,}
    | gh[pousr]_[A-Za-z0-9]{30,}
    | github_pat_[A-Za-z0-9_]{40,}
    | glpat-[A-Za-z0-9_-]{20,}
    | AIza[0-9A-Za-z_-]{35}
    | xox[abprs]-[0-9A-Za-z-]{10,}
    | (?:sk|rk)_live_[A-Za-z0-9]{16,}
    | (?:AKIA|ASIA)[0-9A-Z]{16}
    | hf_[A-Za-z0-9]{20,}
    | gsk_[A-Za-z0-9_-]{20,}
    | xai-[A-Za-z0-9_-]{20,}
    | npm_[A-Za-z0-9_-]{20,}
    | pypi-[A-Za-z0-9_-]{20,}
    | dop_v1_[A-Za-z0-9_-]{20,}
    | SG\.[A-Za-z0-9_-]{16,}
    | (?:cfut|cfat|cfk|cfoat)_[A-Za-z0-9_-]{16,}
    | v1\.0-[A-Za-z0-9]{16,}-[A-Za-z0-9]{40,}",
    )
});
static JWT: LazyLock<Regex> =
    LazyLock::new(|| compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{2,}\.[A-Za-z0-9_-]{8,}"));
static URL_PASSWORD: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r#"(?i)\b(?:https?|ftp)://[^/?#\s:@"'<>]*:([^@/?#\s"'<>]+)@(?:\[[A-Fa-f0-9:]|[\pL\pN])"#,
    )
});
// Consume URL paths and HTTP request targets without capturing a username.
static USER_PATH: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r#"(?ix)
    \b(?:[a-z][a-z0-9+.-]*://[^/?\x23\s<>"']|(?-i:GET|HEAD|POST|PUT|PATCH|DELETE|OPTIONS)[\t\x20]+/)[^\s<>"']*
    |(?:/home/|[/\\]users[/\\]|documents\x20and\x20settings[/\\])(\.*[\pL\pN\pM_-][\pL\pN\pM._-]*)"#,
    )
});
// Only the directory prefixes in USER_PATH can introduce a username capture.
static USER_PATH_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    compile(r"(?ix) /home/ | [/\\]users[/\\] | documents\x20and\x20settings[/\\]")
});
static USER_HOST: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?mx)
    (?:[$>\x23][\t\x20]*|(?:^|[\t\x20;&|])(?:[^\s;&|]*/)?(?:ssh|scp|sftp|rsync|mosh|ssh-copy-id)
        (?:[\t\x20]+-[^\s]+(?:[\t\x20]+[^\s@-][^\s@]*)?)*[\t\x20]+)
    \b([\pL_][\pL\pN\pM_.-]*)@([A-Za-z0-9][A-Za-z0-9_.-]*)\b",
    )
});
static HOST_LABEL: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?im)^[\t\p{Zs}]*(?:hostname|host name|computer name|machine name|device name)[\t\p{Zs}]*[:=][\t\p{Zs}]*([\pL\pN][\pL\pN\pM_.-]*)",
    )
});
static USER_LABEL: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?im)^[\t\p{Zs}]*(?:user|username|login|logname)[\t\p{Zs}]*[:=][\t\p{Zs}]*([\pL\pN\pM._-]+)",
    )
});

/// Builds the full deterministic built-in detector inventory.
pub(crate) fn rules() -> Vec<(Matcher, Replacement)> {
    rules_for(BuiltinKind::ALL)
}

/// Builds the deterministic built-in detectors for the requested `kinds`.
pub(crate) fn rules_for(
    kinds: impl IntoIterator<Item = BuiltinKind>,
) -> Vec<(Matcher, Replacement)> {
    let mut enabled = [false; 7];
    for kind in kinds {
        enabled[kind_index(kind)] = true;
    }
    let mut out = Vec::new();
    if enabled[kind_index(BuiltinKind::Email)] {
        out.push((
            Matcher::custom(|text| Ok(find_email(text))),
            marker("EMAIL"),
        ));
    }
    if enabled[kind_index(BuiltinKind::Ip)] {
        out.push((Matcher::custom(|text| Ok(find_ip(text))), marker("IP")));
    }
    if enabled[kind_index(BuiltinKind::UrlPassword)] {
        out.push((
            requires(Matcher::from_regex(URL_PASSWORD.clone()), b"@"),
            marker("PASSWORD"),
        ));
    }
    if enabled[kind_index(BuiltinKind::Username)] {
        let user_path = Matcher::from_regex(USER_PATH.clone());
        out.push((
            requires(
                Matcher::custom(move |text| {
                    if USER_PATH_PREFIX.is_match(text) {
                        user_path.find(text)
                    } else {
                        Ok(Vec::new())
                    }
                }),
                b"/\\",
            ),
            marker("USERNAME"),
        ));
        out.push((
            requires(Matcher::custom(|text| Ok(find_user_host(text, 1))), b"@"),
            marker("USERNAME"),
        ));
    }
    if enabled[kind_index(BuiltinKind::Hostname)] {
        out.push((
            requires(Matcher::custom(|text| Ok(find_user_host(text, 2))), b"@"),
            marker("HOSTNAME"),
        ));
        out.push((
            requires(Matcher::from_regex(HOST_LABEL.clone()), b":="),
            marker("HOSTNAME"),
        ));
    }
    if enabled[kind_index(BuiltinKind::Username)] {
        out.push((
            requires(Matcher::from_regex(USER_LABEL.clone()), b":="),
            marker("USERNAME"),
        ));
    }
    if enabled[kind_index(BuiltinKind::ApiKey)] {
        out.push((
            requires(
                Matcher::custom(|text| Ok(find_bounded(&API_KEY, text).collect())),
                b"_-AS",
            ),
            marker("API_KEY"),
        ));
    }
    if enabled[kind_index(BuiltinKind::Jwt)] {
        out.push((
            Matcher::custom(|text| {
                Ok(find_bounded(&JWT, text)
                    .filter(|span| jwt_value(&text[span.clone()]))
                    .collect())
            }),
            marker("TOKEN"),
        ));
    }
    out
}

const fn kind_index(kind: BuiltinKind) -> usize {
    match kind {
        BuiltinKind::Email => 0,
        BuiltinKind::Ip => 1,
        BuiltinKind::UrlPassword => 2,
        BuiltinKind::Username => 3,
        BuiltinKind::Hostname => 4,
        BuiltinKind::ApiKey => 5,
        BuiltinKind::Jwt => 6,
    }
}

// Every match must contain at least one of these ASCII bytes.
fn requires(matcher: Matcher, any_of: &'static [u8]) -> Matcher {
    Matcher::custom(move |text| {
        let bytes = text.as_bytes();
        let found = any_of.chunks(3).any(|needles| match *needles {
            [first] => memchr(first, bytes).is_some(),
            [first, second] => memchr2(first, second, bytes).is_some(),
            [first, second, third] => memchr3(first, second, third, bytes).is_some(),
            _ => unreachable!("chunks contain one to three bytes"),
        });
        if found {
            matcher.find(text)
        } else {
            Ok(Vec::new())
        }
    })
}

fn marker(kind: &str) -> Replacement {
    Replacement::marker(kind).expect("built-in marker template is valid")
}

fn find_email(text: &str) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    let has_domain = memchr_iter(b'@', bytes).any(|at| {
        let domain = &bytes[at + 1..];
        if domain.starts_with(b"[") {
            return true;
        }
        // Named domains need a dot followed by another label. Let the regex
        // resolve Unicode categories and validate label boundaries.
        let mut suffix = domain
            .iter()
            .copied()
            .skip_while(|&byte| !byte.is_ascii() || byte.is_ascii_alphanumeric() || byte == b'-');
        suffix.next() == Some(b'.')
            && suffix
                .next()
                .is_some_and(|byte| !byte.is_ascii() || byte.is_ascii_alphanumeric())
    });
    if !has_domain {
        return Vec::new();
    }
    EMAIL
        .find_iter(text)
        .filter_map(|matched| {
            let span = matched.range();
            let before = text[..span.start].trim_end_matches('.');
            let after = &text[span.end..];
            if joins_value(before.chars().rev()) || joins_value(after.chars()) {
                return None;
            }
            let (local, domain) = matched.as_str().rsplit_once('@')?;
            if local.eq_ignore_ascii_case("git")
                && after
                    .strip_prefix(':')
                    .and_then(|path| path.chars().next())
                    .is_some_and(|first| {
                        first.is_alphanumeric() || matches!(first, '/' | '~' | '.')
                    })
            {
                return None;
            }
            if let Some(literal) = domain
                .strip_prefix('[')
                .and_then(|domain| domain.strip_suffix(']'))
            {
                if let Some((_, ipv6)) = literal.split_once(':') {
                    ipv6.parse::<Ipv6Addr>().ok()?;
                } else {
                    literal.parse::<Ipv4Addr>().ok()?;
                }
            }
            Some(span)
        })
        .collect()
}

/// Finds the user (group 1) or host (group 2) of a shell `user@host` argument.
fn find_user_host(text: &str, group: usize) -> Vec<Range<usize>> {
    let bytes = text.as_bytes();
    if memchr3(b'$', b'#', b'>', bytes).is_none()
        && !["ssh", "scp", "sftp", "rsync", "mosh"]
            .into_iter()
            .any(|command| memmem::find(bytes, command.as_bytes()).is_some())
    {
        return Vec::new();
    }
    USER_HOST
        .captures_iter(text)
        .filter_map(|captures| captures.get(group))
        .map(|matched| matched.range())
        .collect()
}

fn find_ip(text: &str) -> Vec<Range<usize>> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    if memchr(b':', bytes).is_some() {
        spans.extend(find_ipv6(text));
    }
    if memchr(b'.', bytes).is_some() {
        spans.extend(
            find_bounded(&IPV4, text).filter(|span| text[span.clone()].parse::<Ipv4Addr>().is_ok()),
        );
    }
    spans
}

fn find_ipv6(text: &str) -> impl Iterator<Item = Range<usize>> {
    IPV6.find_iter(text).filter_map(move |matched| {
        let (address, zone) = matched
            .as_str()
            .split_once('%')
            .unwrap_or((matched.as_str(), ""));
        let mut candidate = address.trim_end_matches('.');
        let mut start = matched.start();
        if joins_value(text[..start].chars().rev()) {
            let (label_tail, address) = candidate.split_once(':')?;
            start += label_tail.len() + 1;
            candidate = address;
        }
        if candidate.parse::<Ipv6Addr>().is_err() {
            candidate = candidate.strip_suffix(':')?;
            candidate.parse::<Ipv6Addr>().ok()?;
        }
        let span = start..start + candidate.len();
        let end = if zone.is_empty() {
            span.end
        } else {
            matched.end()
        };
        bounded(text, start..end).then_some(span)
    })
}

fn jwt_value(value: &str) -> bool {
    let mut parts = value.split('.');
    let Some(header_bytes) = parts
        .next()
        .and_then(|part| URL_SAFE_NO_PAD.decode(part).ok())
    else {
        return false;
    };
    let Some(claims_bytes) = parts
        .next()
        .and_then(|part| URL_SAFE_NO_PAD.decode(part).ok())
    else {
        return false;
    };
    let Ok(header) = std::str::from_utf8(&header_bytes) else {
        return false;
    };
    let Ok(claims) = std::str::from_utf8(&claims_bytes) else {
        return false;
    };
    json_object_has_nonempty_string(header, "alg") && is_valid_json_object(claims)
}

fn find_bounded(regex: &Regex, text: &str) -> impl Iterator<Item = Range<usize>> {
    regex
        .find_iter(text)
        .map(|matched| matched.range())
        .filter(move |span| bounded(text, span.clone()))
}

// Minimal RFC 8259 JSON object validator for JWT header/claims verification,
// avoiding a `serde_json` dependency in `mpx-redact`.
struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    const fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn eat(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// Parses a JSON string and returns its raw inner slice (between quotes).
    fn parse_string(&mut self) -> Option<&'a [u8]> {
        if !self.eat(b'"') {
            return None;
        }
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'"' => {
                    let inner = &self.bytes[start..self.pos];
                    self.pos += 1;
                    return Some(inner);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = *self.bytes.get(self.pos)?;
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4)?;
                            if !hex.iter().all(u8::is_ascii_hexdigit) {
                                return None;
                            }
                            self.pos += 4;
                        }
                        _ => return None,
                    }
                }
                0x00..=0x1F => return None,
                _ => self.pos += 1,
            }
        }
        None
    }

    fn parse_value(&mut self, depth: usize) -> bool {
        if depth > 64 {
            return false;
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().is_some(),
            Some(b'{') => self.parse_object(depth + 1, None).is_some(),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b't') => self.eat_bytes(b"true"),
            Some(b'f') => self.eat_bytes(b"false"),
            Some(b'n') => self.eat_bytes(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => false,
        }
    }

    fn eat_bytes(&mut self, lit: &[u8]) -> bool {
        if self
            .bytes
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(lit))
        {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_number(&mut self) -> bool {
        self.eat(b'-');
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return false,
        }
        if self.eat(b'.') {
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return false;
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return false;
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        true
    }

    fn parse_array(&mut self, depth: usize) -> bool {
        if !self.eat(b'[') {
            return false;
        }
        self.skip_ws();
        if self.eat(b']') {
            return true;
        }
        loop {
            if !self.parse_value(depth) {
                return false;
            }
            self.skip_ws();
            if self.eat(b',') {
                continue;
            }
            return self.eat(b']');
        }
    }

    /// Parses a JSON object. If `target_key` is `Some`, returns whether that key
    /// was seen with a nonempty string value.
    fn parse_object(&mut self, depth: usize, target_key: Option<&[u8]>) -> Option<bool> {
        if !self.eat(b'{') {
            return None;
        }
        let mut found = false;
        self.skip_ws();
        if self.eat(b'}') {
            return Some(false);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if !self.eat(b':') {
                return None;
            }
            self.skip_ws();
            if target_key == Some(key) && self.peek() == Some(b'"') {
                let value = self.parse_string()?;
                if !value.is_empty() {
                    found = true;
                }
            } else if !self.parse_value(depth) {
                return None;
            }
            self.skip_ws();
            if self.eat(b',') {
                continue;
            }
            return self.eat(b'}').then_some(found);
        }
    }

    fn is_eof(&mut self) -> bool {
        self.skip_ws();
        self.pos == self.bytes.len()
    }
}

fn is_valid_json_object(text: &str) -> bool {
    let mut cursor = JsonCursor::new(text);
    cursor.skip_ws();
    cursor.parse_object(0, None).is_some() && cursor.is_eof()
}

fn json_object_has_nonempty_string(text: &str, key: &str) -> bool {
    let mut cursor = JsonCursor::new(text);
    cursor.skip_ws();
    cursor.parse_object(0, Some(key.as_bytes())) == Some(true) && cursor.is_eof()
}
