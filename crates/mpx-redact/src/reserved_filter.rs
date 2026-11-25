/// A fixed-size Bloom filter of four-byte substrings in reserved text.
///
/// Every window in a possible match must have been seen. A hit still needs the
/// exact collision search, including its boundary checks.
pub(crate) struct ReservedFilter {
    bits: Box<[u64]>,
}

impl ReservedFilter {
    const WORDS: usize = 4096;

    pub(crate) fn new<'a>(texts: impl Iterator<Item = &'a str>) -> Self {
        let mut filter = Self {
            bits: vec![0; Self::WORDS].into_boxed_slice(),
        };
        for text in texts {
            filter.insert(text);
        }
        filter
    }

    pub(crate) fn insert(&mut self, text: &str) {
        for window in text.as_bytes().array_windows() {
            let (word, mask) = Self::position(*window);
            self.bits[word] |= mask;
        }
    }

    pub(crate) fn may_contain(&self, text: &str) -> bool {
        text.as_bytes().array_windows().all(|window| {
            let (word, mask) = Self::position(*window);
            self.bits[word] & mask != 0
        })
    }

    const fn position(bytes: [u8; 4]) -> (usize, u64) {
        let value = u32::from_le_bytes(bytes);
        let hash = (value ^ (value >> 16)).wrapping_mul(0x9e37_79b1);
        let index = (hash >> (u32::BITS - (Self::WORDS * 64).ilog2())) as usize;
        (index / 64, 1 << (index % 64))
    }
}
