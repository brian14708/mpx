use std::fmt::{self, Write as _};

use crate::{ReplacementMap, Restorer};

/// Incrementally restores generated replacements inside JSON string values
/// across UTF-8 text chunks.
///
/// Object keys and non-string JSON tokens pass through unchanged. Restored
/// values are JSON-escaped on emission so the output remains valid JSON without
/// buffering the entire document.
pub struct JsonRestorer {
    replacements: ReplacementMap,
    containers: Vec<Container>,
    state: LexState,
    decoded: String,
    restored: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Object { expect_key: bool },
    Array,
}

enum LexState {
    Outside,
    Key { escaped: bool },
    Value(ValueState),
}

struct ValueState {
    restorer: Restorer,
    escape: EscapeState,
}

enum EscapeState {
    None,
    Backslash,
    Unicode {
        hex: [u8; 4],
        len: usize,
        high_surrogate: Option<u16>,
    },
    /// Saw a high surrogate `\uD800..\uDBFF`; waiting for `\` of a low surrogate.
    SurrogateSlash(u16),
    /// Saw `\uXXXX\` after a high surrogate; waiting for `u`.
    SurrogateU(u16),
}

impl fmt::Debug for JsonRestorer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonRestorer")
            .field("depth", &self.containers.len())
            .finish_non_exhaustive()
    }
}

impl JsonRestorer {
    pub(crate) const fn new(replacements: ReplacementMap) -> Self {
        Self {
            replacements,
            containers: Vec::new(),
            state: LexState::Outside,
            decoded: String::new(),
            restored: String::new(),
        }
    }

    /// Consumes one UTF-8 JSON chunk and returns text ready for delivery.
    #[must_use]
    pub fn push(&mut self, chunk: &str) -> String {
        let mut output = String::with_capacity(chunk.len());
        self.push_into(chunk, &mut output);
        output
    }

    /// Consumes one UTF-8 JSON chunk and appends text ready for delivery to `output`.
    pub fn push_into(&mut self, chunk: &str, output: &mut String) {
        let mut rest = chunk;
        while !rest.is_empty() {
            match &mut self.state {
                LexState::Outside => {
                    rest = self.step_outside(rest, output);
                }
                LexState::Key { .. } => {
                    rest = self.step_key(rest, output);
                }
                LexState::Value(_) => {
                    rest = self.step_value(rest, output);
                }
            }
        }
    }

    /// Ends the JSON stream and returns any remaining buffered text.
    #[must_use]
    pub fn finish(self) -> String {
        let mut output = String::new();
        self.finish_into(&mut output);
        output
    }

    /// Ends the JSON stream and appends any remaining buffered text to `output`.
    pub fn finish_into(mut self, output: &mut String) {
        if let LexState::Value(value) = self.state {
            self.restored.clear();
            value.restorer.finish_into(&mut self.restored);
            write_json_escaped(&self.restored, output);
            flush_incomplete_escape(&value.escape, output);
        }
    }

    fn step_outside<'a>(&mut self, input: &'a str, output: &mut String) -> &'a str {
        for (idx, ch) in input.char_indices() {
            match ch {
                '{' => self.containers.push(Container::Object { expect_key: true }),
                '[' => self.containers.push(Container::Array),
                '}' | ']' => {
                    self.containers.pop();
                }
                ',' => {
                    if let Some(Container::Object { expect_key }) = self.containers.last_mut() {
                        *expect_key = true;
                    }
                }
                ':' => {
                    if let Some(Container::Object { expect_key }) = self.containers.last_mut() {
                        *expect_key = false;
                    }
                }
                '"' => {
                    output.push_str(&input[..=idx]);
                    let is_key = matches!(
                        self.containers.last(),
                        Some(Container::Object { expect_key: true })
                    );
                    self.state = if is_key {
                        LexState::Key { escaped: false }
                    } else {
                        LexState::Value(ValueState {
                            restorer: self.replacements.restorer(),
                            escape: EscapeState::None,
                        })
                    };
                    return &input[idx + 1..];
                }
                _ => {}
            }
        }
        output.push_str(input);
        ""
    }

    fn step_key<'a>(&mut self, input: &'a str, output: &mut String) -> &'a str {
        let LexState::Key { escaped } = &mut self.state else {
            unreachable!("step_key called outside Key state");
        };
        for (idx, ch) in input.char_indices() {
            if *escaped {
                *escaped = false;
            } else if ch == '\\' {
                *escaped = true;
            } else if ch == '"' {
                output.push_str(&input[..=idx]);
                self.state = LexState::Outside;
                return &input[idx + 1..];
            }
        }
        output.push_str(input);
        ""
    }

    fn step_value<'a>(&mut self, input: &'a str, output: &mut String) -> &'a str {
        self.decoded.clear();
        let mut closed_at = None;

        {
            let LexState::Value(value) = &mut self.state else {
                unreachable!("step_value called outside Value state");
            };
            let mut cursor = 0;
            while cursor < input.len() {
                if matches!(value.escape, EscapeState::None) {
                    let tail = &input[cursor..];
                    if let Some(pos) = memchr::memchr2(b'"', b'\\', tail.as_bytes()) {
                        self.decoded.push_str(&tail[..pos]);
                        cursor += pos + 1;
                        if tail.as_bytes()[pos] == b'"' {
                            closed_at = Some(cursor);
                            break;
                        }
                        value.escape = EscapeState::Backslash;
                    } else {
                        self.decoded.push_str(tail);
                        cursor = input.len();
                    }
                } else {
                    cursor +=
                        decode_escape_step(&mut value.escape, &input[cursor..], &mut self.decoded);
                }
            }

            if !self.decoded.is_empty() {
                self.restored.clear();
                value.restorer.push_into(&self.decoded, &mut self.restored);
                write_json_escaped(&self.restored, output);
            }
        }

        if let Some(end) = closed_at {
            let LexState::Value(value) = std::mem::replace(&mut self.state, LexState::Outside)
            else {
                unreachable!("matched Value state");
            };
            self.restored.clear();
            value.restorer.finish_into(&mut self.restored);
            write_json_escaped(&self.restored, output);
            output.push('"');
            &input[end..]
        } else {
            ""
        }
    }
}

fn decode_escape_step(escape: &mut EscapeState, tail: &str, decoded: &mut String) -> usize {
    match escape {
        EscapeState::None => 0,
        EscapeState::Backslash => decode_backslash(escape, tail, decoded),
        EscapeState::Unicode { .. } => decode_unicode_digit(escape, tail.as_bytes()[0], decoded),
        EscapeState::SurrogateSlash(hi) => {
            let hi = *hi;
            if tail.as_bytes()[0] == b'\\' {
                *escape = EscapeState::SurrogateU(hi);
                1
            } else {
                write!(decoded, "\\u{hi:04x}").expect("writing to String");
                *escape = EscapeState::None;
                0
            }
        }
        EscapeState::SurrogateU(hi) => {
            let hi = *hi;
            if tail.as_bytes()[0] == b'u' {
                *escape = EscapeState::Unicode {
                    hex: [0; 4],
                    len: 0,
                    high_surrogate: Some(hi),
                };
                1
            } else {
                write!(decoded, "\\u{hi:04x}\\").expect("writing to String");
                *escape = EscapeState::None;
                0
            }
        }
    }
}

fn decode_backslash(escape: &mut EscapeState, tail: &str, decoded: &mut String) -> usize {
    let ch = tail.chars().next().expect("nonempty tail");
    let simple = match ch {
        '"' => Some('"'),
        '\\' => Some('\\'),
        '/' => Some('/'),
        'b' => Some('\u{0008}'),
        'f' => Some('\u{000C}'),
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        _ => None,
    };
    if let Some(unescaped) = simple {
        decoded.push(unescaped);
        *escape = EscapeState::None;
    } else if ch == 'u' {
        *escape = EscapeState::Unicode {
            hex: [0; 4],
            len: 0,
            high_surrogate: None,
        };
    } else {
        decoded.push('\\');
        decoded.push(ch);
        *escape = EscapeState::None;
    }
    ch.len_utf8()
}

fn decode_unicode_digit(escape: &mut EscapeState, byte: u8, decoded: &mut String) -> usize {
    let EscapeState::Unicode {
        hex,
        len,
        high_surrogate,
    } = escape
    else {
        unreachable!("decode_unicode_digit called outside Unicode state");
    };
    if !byte.is_ascii_hexdigit() {
        if let Some(hi) = *high_surrogate {
            write!(decoded, "\\u{hi:04x}").expect("writing to String");
        }
        decoded.push_str("\\u");
        for &b in &hex[..*len] {
            decoded.push(char::from(b));
        }
        *escape = EscapeState::None;
        return 0;
    }
    hex[*len] = byte;
    *len += 1;
    if *len == 4 {
        let code = parse_hex4(*hex);
        let hi = *high_surrogate;
        if let Some(hi) = hi {
            if (0xDC00..=0xDFFF).contains(&code) {
                let scalar =
                    0x10000 + ((u32::from(hi) - 0xD800) << 10) + (u32::from(code) - 0xDC00);
                if let Some(ch) = char::from_u32(scalar) {
                    decoded.push(ch);
                }
            } else {
                write!(decoded, "\\u{hi:04x}\\u{code:04x}").expect("writing to String");
            }
            *escape = EscapeState::None;
        } else if (0xD800..=0xDBFF).contains(&code) {
            *escape = EscapeState::SurrogateSlash(code);
        } else if let Some(ch) = char::from_u32(u32::from(code)) {
            decoded.push(ch);
            *escape = EscapeState::None;
        } else {
            write!(decoded, "\\u{code:04x}").expect("writing to String");
            *escape = EscapeState::None;
        }
    }
    1
}

fn parse_hex4(hex: [u8; 4]) -> u16 {
    let mut value = 0_u16;
    for byte in hex {
        let nibble = match byte {
            b'0'..=b'9' => u16::from(byte - b'0'),
            b'a'..=b'f' => u16::from(byte - b'a' + 10),
            b'A'..=b'F' => u16::from(byte - b'A' + 10),
            _ => 0,
        };
        value = (value << 4) | nibble;
    }
    value
}

fn flush_incomplete_escape(escape: &EscapeState, output: &mut String) {
    match escape {
        EscapeState::None => {}
        EscapeState::Backslash => output.push('\\'),
        EscapeState::Unicode {
            hex,
            len,
            high_surrogate,
        } => {
            if let Some(hi) = high_surrogate {
                write!(output, "\\u{hi:04x}").expect("writing to String");
            }
            output.push_str("\\u");
            for &b in &hex[..*len] {
                output.push(char::from(b));
            }
        }
        EscapeState::SurrogateSlash(hi) => {
            write!(output, "\\u{hi:04x}").expect("writing to String");
        }
        EscapeState::SurrogateU(hi) => {
            write!(output, "\\u{hi:04x}\\").expect("writing to String");
        }
    }
}

fn write_json_escaped(text: &str, output: &mut String) {
    let bytes = text.as_bytes();
    let mut start = 0;
    for (idx, &byte) in bytes.iter().enumerate() {
        let escaped = match byte {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0C => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1F => {
                output.push_str(&text[start..idx]);
                write!(output, "\\u{byte:04x}").expect("writing to String");
                start = idx + 1;
                continue;
            }
            _ => continue,
        };
        output.push_str(&text[start..idx]);
        output.push_str(escaped);
        start = idx + 1;
    }
    output.push_str(&text[start..]);
}
