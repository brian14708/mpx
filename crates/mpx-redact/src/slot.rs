use std::{
    collections::HashSet,
    fmt::{self, Write},
    ops::RangeInclusive,
    sync::Arc,
};

use sha2::{Digest, Sha256};

use crate::{Error, replacement_template::is_single_value};

type CustomGenerator = dyn Fn([u8; 32], usize, &mut String) + Send + Sync;

/// Describes how to fill one `{}` in a replacement template.
#[derive(Clone)]
pub struct Slot(SlotKind);

#[derive(Clone)]
enum SlotKind {
    Literal(String),
    WordList(Arc<[String]>),
    Digits(usize),
    Base16(usize),
    Base32(usize),
    Number(RangeInclusive<u64>),
    Custom(Arc<CustomGenerator>),
}

impl fmt::Debug for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            SlotKind::Literal(_) => f.debug_tuple("Literal").finish_non_exhaustive(),
            SlotKind::WordList(words) => f
                .debug_struct("WordList")
                .field("value_count", &words.len())
                .finish(),
            SlotKind::Digits(width) => f.debug_tuple("Digits").field(width).finish(),
            SlotKind::Base16(width) => f.debug_tuple("Base16").field(width).finish(),
            SlotKind::Base32(width) => f.debug_tuple("Base32").field(width).finish(),
            SlotKind::Number(range) => f.debug_tuple("Number").field(range).finish(),
            SlotKind::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

impl Slot {
    /// Fills a slot with fixed text. The text must be nonempty.
    #[must_use]
    pub fn literal(value: impl Into<String>) -> Self {
        Self(SlotKind::Literal(value.into()))
    }

    /// Wraps a deterministic custom generator for use in a positional template.
    ///
    /// The closure receives the 32-byte keyed seed derived from the matched text,
    /// the zero-based slot index, and an empty output buffer to append to.
    #[must_use]
    pub fn custom(
        generator: impl Fn([u8; 32], usize, &mut String) + Send + Sync + 'static,
    ) -> Self {
        Self(SlotKind::Custom(Arc::new(generator)))
    }

    /// Selects a value from an ordered list, keeping the first occurrence of each value.
    ///
    /// A template rejects a slot backed by an empty list.
    ///
    /// # Errors
    /// Returns an error if an entry is empty or contains characters outside a
    /// single template value.
    pub fn wordlist(values: impl IntoIterator<Item = impl Into<String>>) -> Result<Self, Error> {
        let mut seen = HashSet::new();
        let mut unique = Vec::new();
        for (index, value) in values.into_iter().enumerate() {
            let value = value.into();
            if !is_single_value(&value) {
                return Err(Error::InvalidTemplate {
                    message: format!("word list entry {index} must be a single value"),
                });
            }
            if seen.insert(value.clone()) {
                unique.push(value);
            }
        }
        Ok(Self(SlotKind::WordList(unique.into())))
    }

    /// Creates a positional generator for decimal digits with leading zeros.
    #[must_use]
    pub const fn digits(width: usize) -> Self {
        Self(SlotKind::Digits(width))
    }

    /// Creates a positional generator for lowercase hexadecimal digits.
    #[must_use]
    pub const fn base16(width: usize) -> Self {
        Self(SlotKind::Base16(width))
    }

    /// Creates a positional generator for lowercase Base32 digits.
    #[must_use]
    pub const fn base32(width: usize) -> Self {
        Self(SlotKind::Base32(width))
    }

    /// Creates a positional generator for numbers in an inclusive range.
    #[must_use]
    pub const fn number(range: RangeInclusive<u64>) -> Self {
        Self(SlotKind::Number(range))
    }

    pub(crate) fn is_empty(&self) -> bool {
        match &self.0 {
            SlotKind::Literal(value) => value.is_empty(),
            SlotKind::WordList(words) => words.is_empty(),
            SlotKind::Digits(width) | SlotKind::Base16(width) | SlotKind::Base32(width) => {
                *width == 0
            }
            SlotKind::Number(range) => range.is_empty(),
            SlotKind::Custom(_) => false,
        }
    }

    pub(crate) fn generate(&self, seed: [u8; 32], slot_idx: usize, output: &mut String) {
        match &self.0 {
            SlotKind::Literal(value) => output.push_str(value),
            SlotKind::WordList(words) => {
                let seed = slot_seed(seed, slot_idx, 8);
                let count = u64::try_from(words.len()).expect("word list fits in u64");
                if count != 0 {
                    let index =
                        usize::try_from(seed_u64(&seed) % count).expect("valid word list index");
                    output.push_str(&words[index]);
                }
            }
            SlotKind::Digits(width) => {
                let mut seed = slot_seed(seed, slot_idx, *width);
                let mut remaining = *width;
                while remaining > 0 {
                    let count = remaining.min(seed.len());
                    for &byte in &seed[..count] {
                        output.push(char::from(b'0' + byte % 10));
                    }
                    remaining -= count;
                    if remaining > 0 {
                        seed = Sha256::digest(seed).into();
                    }
                }
            }
            SlotKind::Base16(width) => {
                encode_prefix(
                    slot_seed(seed, slot_idx, width.div_ceil(2)),
                    *width,
                    4,
                    b"0123456789abcdef",
                    output,
                );
            }
            SlotKind::Base32(width) => {
                encode_prefix(
                    slot_seed(seed, slot_idx, width.saturating_mul(5).div_ceil(8)),
                    *width,
                    5,
                    b"abcdefghijklmnopqrstuvwxyz234567",
                    output,
                );
            }
            SlotKind::Number(range) => {
                if range.is_empty() {
                    return;
                }
                let seed = slot_seed(seed, slot_idx, 8);
                let seed = seed_u64(&seed);
                // The full u64 range has 2^64 values, so its count overflows; every seed is then in range.
                let index = (range.end() - range.start())
                    .checked_add(1)
                    .map_or(seed, |count| seed % count);
                let number = range.start() + index;
                write!(output, "{number}").expect("writing to a String");
            }
            SlotKind::Custom(generator) => generator(seed, slot_idx, output),
        }
    }
}

const fn seed_u64(seed: &[u8; 32]) -> u64 {
    u64::from_be_bytes(*seed.first_chunk::<8>().expect("8 bytes"))
}

/// Short values use disjoint chunks of the base digest; wide or later slots
/// retain the full SHA-256 derivation.
fn slot_seed(base: [u8; 32], slot_idx: usize, needed_bytes: usize) -> [u8; 32] {
    if slot_idx == 0 {
        return base;
    }
    if needed_bytes <= 8 && slot_idx < 4 {
        let mut seed = base;
        seed.rotate_left(slot_idx * 8);
        return seed;
    }
    let mut hash = Sha256::new();
    hash.update(base);
    hash.update(
        u64::try_from(slot_idx)
            .expect("template slot index fits in u64")
            .to_be_bytes(),
    );
    hash.finalize().into()
}

fn encode_prefix(
    mut digest: [u8; 32],
    mut remaining: usize,
    bits_per_digit: u32,
    alphabet: &[u8],
    output: &mut String,
) {
    let mask = (1_u16 << bits_per_digit) - 1;
    while remaining > 0 {
        let mut buffer = 0_u16;
        let mut buffered_bits = 0;
        for byte in digest {
            buffer = (buffer << 8) | u16::from(byte);
            buffered_bits += 8;
            while buffered_bits >= bits_per_digit {
                buffered_bits -= bits_per_digit;
                let index = (buffer >> buffered_bits) & mask;
                output.push(char::from(alphabet[usize::from(index)]));
                remaining -= 1;
                if remaining == 0 {
                    return;
                }
            }
        }
        if buffered_bits > 0 {
            let index = (buffer << (bits_per_digit - buffered_bits)) & mask;
            output.push(char::from(alphabet[usize::from(index)]));
            remaining -= 1;
        }
        if remaining > 0 {
            digest = Sha256::digest(digest).into();
        }
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::slot_seed;
    use crate::{Error, Matcher, Redactor, Replacement, Rules, Slot};

    fn email_matcher() -> Matcher {
        Matcher::regex(
            r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,63}",
        )
        .unwrap()
    }

    #[test]
    fn templates_bind_word_lists() {
        let original = "person@corp.example";
        let first_names = Slot::wordlist(["ada", "mira"]).unwrap();
        let last_names = Slot::wordlist(["chen", "patel"]).unwrap();
        let domains = Slot::wordlist(["example.com", "example.net"]).unwrap();
        let mask =
            Replacement::template("{}-{}@{}", [first_names.clone(), last_names, domains]).unwrap();
        let rules = Rules::new([(email_matcher(), mask)]);
        let mut redactor = Redactor::new(&rules);
        let alias = redactor.mask(original).unwrap().into_owned();
        let (name, domain) = alias.split_once('@').unwrap();
        let (first, last) = name.split_once('-').unwrap();
        assert!(matches!(first, "ada" | "mira"));
        assert!(matches!(last, "chen" | "patel"));
        assert!(matches!(domain, "example.com" | "example.net"));
        assert_eq!(redactor.finish().restore(&alias), original);

        let mask = Replacement::template(
            "{}-{}@{}",
            [
                first_names,
                Slot::wordlist(["support"]).unwrap(),
                Slot::wordlist(["mail.example.invalid"]).unwrap(),
            ],
        )
        .unwrap();
        let rules = Rules::new([(email_matcher(), mask)]);
        let mut redactor = Redactor::new(&rules);
        let alias = redactor.mask(original).unwrap().into_owned();
        assert!(alias.ends_with("-support@mail.example.invalid"));
        assert_eq!(redactor.finish().restore(&alias), original);
    }

    #[test]
    fn rejects_aliases_with_an_empty_generator() {
        assert!(matches!(
            Replacement::template("{}", []),
            Err(Error::InvalidTemplate { .. })
        ));
        assert!(matches!(
            Replacement::template("{}", [Slot::digits(0)]),
            Err(Error::InvalidTemplate { .. })
        ));
        assert!(matches!(
            Replacement::template(
                "{}",
                [Slot::number(std::ops::RangeInclusive::new(2025, 1970))]
            ),
            Err(Error::InvalidTemplate { .. })
        ));

        let result = Replacement::template(
            "{}-{}",
            [Slot::wordlist([] as [&str; 0]).unwrap(), Slot::digits(4)],
        );
        assert!(matches!(result, Err(Error::InvalidTemplate { .. })));
    }

    #[test]
    fn base_generators_use_standard_encoding_prefixes() {
        let digest = std::array::from_fn(|index| u8::try_from(index).unwrap());
        let hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        let base32 = "aaaqeayeaudaocajbifqydiob4ibceqtcqkrmfyydenbwha5dypq";
        assert_eq!(generated(&Slot::base16(5), digest), &hex[..5]);
        assert_eq!(generated(&Slot::base32(8), digest), &base32[..8]);
        assert_eq!(generated(&Slot::base16(64), digest), hex);
        assert_eq!(generated(&Slot::base32(52), digest), base32);
        assert_eq!(generated(&Slot::base16(68), digest), format!("{hex}630d"));
        assert_eq!(
            generated(&Slot::base32(56), digest),
            format!("{base32}mmg4")
        );
    }

    #[test]
    fn short_slots_draw_disjoint_digest_chunks() {
        let base = std::array::from_fn(|index| u8::try_from(index).unwrap());
        assert_eq!(slot_seed(base, 0, 32), base);
        for index in 1..4 {
            assert_eq!(slot_seed(base, index, 8)[..8], base[index * 8..][..8]);
        }
        assert_eq!(generated_at(&Slot::base16(16), base, 1), "08090a0b0c0d0e0f");

        for (index, width) in [(1, 9), (4, 8)] {
            let mut hash = Sha256::new();
            hash.update(base);
            hash.update((index as u64).to_be_bytes());
            let expected: [u8; 32] = hash.finalize().into();
            assert_eq!(slot_seed(base, index, width), expected);
        }
    }

    fn generated(slot: &Slot, seed: [u8; 32]) -> String {
        generated_at(slot, seed, 0)
    }

    fn generated_at(slot: &Slot, seed: [u8; 32], slot_idx: usize) -> String {
        let mut output = String::new();
        slot.generate(seed, slot_idx, &mut output);
        output
    }
}
