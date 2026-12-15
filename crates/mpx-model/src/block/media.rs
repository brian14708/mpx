//! Construction of media sources and their semantic wrappers.

use crate::{AudioBlock, BlobReference, Extensions, FileBlock, FileStore, ImageBlock, MediaSource};
use base64::{Engine as _, engine::general_purpose::STANDARD};

impl MediaSource {
    /// A URL without an explicit MIME hint.
    pub fn url(url: impl Into<String>) -> Self {
        Self::Url {
            url: url.into(),
            media_type: None,
        }
    }

    /// Encode bytes once as padded standard base64.
    pub fn bytes(media_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self::Base64 {
            media_type: media_type.into(),
            data: STANDARD.encode(bytes).into(),
        }
    }

    /// A provider-owned file reference.
    pub fn file(owner: FileStore, file_id: impl Into<String>) -> Self {
        Self::File {
            owner: Some(owner),
            file_id: file_id.into(),
            media_type: None,
        }
    }

    /// A reference resolved by the host's blob store.
    #[must_use]
    pub fn blob(blob: BlobReference) -> Self {
        Self::Blob(Box::new(blob))
    }
}

macro_rules! media_payload {
    ($ty:ident, $option:ident) => {
        impl $ty {
            /// Use the given source with default processing options.
            #[must_use]
            pub const fn new(source: MediaSource) -> Self {
                Self {
                    source,
                    $option: None,
                    extensions: Extensions::new(),
                }
            }

            /// Reference a remote resource.
            pub fn url(url: impl Into<String>) -> Self {
                Self::new(MediaSource::url(url))
            }
        }
    };
}
media_payload!(ImageBlock, detail);
media_payload!(FileBlock, filename);
media_payload!(AudioBlock, format);
