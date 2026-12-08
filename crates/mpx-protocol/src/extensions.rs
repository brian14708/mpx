use std::{any::Any, any::TypeId, collections::BTreeMap, fmt};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::DeserializeOwned};

use crate::Protocol;

/// A typed protocol extension.
///
/// Extensions carry semantics understood by an adapter. They are stored by
/// their concrete type, following the extension-map pattern used by Tower
/// middleware, so callers do not need to inspect provider JSON keys. JSON round
/// trips restore the concrete types supported by this crate. Names added by a
/// newer producer remain intact as untyped extension values until they are
/// supported here.
pub trait Extension:
    Clone + PartialEq + Serialize + DeserializeOwned + Send + Sync + 'static
{
    /// Stable name used when normalized requests are serialized.
    const NAME: &'static str;

    /// Returns the protocol whose adapter understands this extension.
    fn protocol(&self) -> Protocol;
}

trait ErasedExtension: Send + Sync {
    fn name(&self) -> &'static str;
    fn protocol(&self) -> Protocol;
    fn type_name(&self) -> &'static str;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
    fn clone_box(&self) -> Box<dyn ErasedExtension>;
    fn equals(&self, other: &dyn ErasedExtension) -> bool;
    fn to_json(&self) -> serde_json::Result<serde_json::Value>;
}

impl<T: Extension> ErasedExtension for T {
    fn name(&self) -> &'static str {
        T::NAME
    }

    fn protocol(&self) -> Protocol {
        Extension::protocol(self)
    }

    fn type_name(&self) -> &'static str {
        std::any::type_name::<T>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn clone_box(&self) -> Box<dyn ErasedExtension> {
        Box::new(self.clone())
    }

    fn equals(&self, other: &dyn ErasedExtension) -> bool {
        other
            .as_any()
            .downcast_ref::<T>()
            .is_some_and(|other| self == other)
    }

    fn to_json(&self) -> serde_json::Result<serde_json::Value> {
        serde_json::to_value(self)
    }
}

/// Typed protocol extensions indexed by their concrete type.
///
/// Each extension type has at most one value. Inserting another value replaces
/// the previous one and returns it, matching the extension access pattern used
/// by Tower middleware.
#[derive(Default)]
pub struct Extensions {
    values: BTreeMap<TypeId, Box<dyn ErasedExtension>>,
    unknown: BTreeMap<String, serde_json::Value>,
}

impl Clone for Extensions {
    fn clone(&self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .map(|(kind, extension)| (*kind, extension.clone_box()))
                .collect(),
            unknown: self.unknown.clone(),
        }
    }
}

impl Extensions {
    /// Creates an empty extension map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an extension, returning the previous value of the same type.
    pub fn insert<T: Extension>(&mut self, extension: T) -> Option<T> {
        self.values
            .insert(TypeId::of::<T>(), Box::new(extension))
            .and_then(|previous| previous.into_any().downcast().ok().map(|value| *value))
    }

    /// Returns the extension of the requested concrete type.
    #[must_use]
    pub fn get<T: Extension>(&self) -> Option<&T> {
        self.values
            .get(&TypeId::of::<T>())
            .and_then(|extension| extension.as_any().downcast_ref())
    }

    /// Returns mutable access to the requested extension type.
    pub fn get_mut<T: Extension>(&mut self) -> Option<&mut T> {
        self.values
            .get_mut(&TypeId::of::<T>())
            .and_then(|extension| extension.as_any_mut().downcast_mut())
    }

    /// Inserts an extension if it is absent and returns mutable access to it.
    pub fn get_or_insert<T: Extension>(&mut self, extension: T) -> &mut T {
        self.get_or_insert_with(|| extension)
    }

    /// Inserts the result of `create` if the type is absent and returns mutable access.
    ///
    /// # Panics
    /// Panics only if the map's `TypeId` key and stored value type become inconsistent.
    pub fn get_or_insert_with<T: Extension>(&mut self, create: impl FnOnce() -> T) -> &mut T {
        self.values
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(create()))
            .as_any_mut()
            .downcast_mut()
            .expect("extension type key matches its value")
    }

    /// Inserts the extension's default value if absent and returns mutable access.
    pub fn get_or_insert_default<T: Extension + Default>(&mut self) -> &mut T {
        self.get_or_insert_with(T::default)
    }

    /// Returns whether an extension of this concrete type is present.
    #[must_use]
    pub fn contains<T: Extension>(&self) -> bool {
        self.values.contains_key(&TypeId::of::<T>())
    }

    /// Removes and returns the extension of the requested concrete type.
    pub fn remove<T: Extension>(&mut self) -> Option<T> {
        self.values
            .remove(&TypeId::of::<T>())
            .and_then(|extension| extension.into_any().downcast().ok().map(|value| *value))
    }

    /// Returns whether no extensions are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty() && self.unknown.is_empty()
    }

    /// Returns the number of stored extensions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len() + self.unknown.len()
    }

    /// Removes every extension.
    pub fn clear(&mut self) {
        self.values.clear();
        self.unknown.clear();
    }

    /// Merges extensions from `other`; values of the same type are replaced.
    pub fn extend(&mut self, other: Self) {
        self.values.extend(other.values);
        self.unknown.extend(other.unknown);
    }
}

impl fmt::Debug for Extensions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let extensions = self
            .values
            .values()
            .map(|extension| {
                (
                    extension.name(),
                    extension.type_name(),
                    extension.protocol(),
                )
            })
            .collect::<Vec<_>>();
        formatter
            .debug_struct("Extensions")
            .field("values", &extensions)
            .field("unknown", &self.unknown)
            .finish()
    }
}

impl PartialEq for Extensions {
    fn eq(&self, other: &Self) -> bool {
        self.values.len() == other.values.len()
            && self.unknown == other.unknown
            && self.values.iter().all(|(kind, value)| {
                other
                    .values
                    .get(kind)
                    .is_some_and(|other| value.equals(other.as_ref()))
            })
    }
}

impl Eq for Extensions {}

impl Serialize for Extensions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut encoded = self.unknown.clone();
        for extension in self.values.values() {
            encoded.insert(
                extension.name().to_owned(),
                extension.to_json().map_err(serde::ser::Error::custom)?,
            );
        }
        encoded.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Extensions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut extensions = Self::default();
        for (kind, value) in BTreeMap::<String, serde_json::Value>::deserialize(deserializer)? {
            match kind.as_str() {
                ChatExtension::NAME => {
                    let extension: ChatExtension =
                        serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                    extensions.insert(extension);
                }
                _ => {
                    extensions.unknown.insert(kind, value);
                }
            }
        }
        Ok(extensions)
    }
}

/// `OpenAI` Chat Completions options that shape the client's response.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatExtension {
    /// Whether the client requested a final usage chunk in a streamed reply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub include_usage: bool,
}

impl Extension for ChatExtension {
    const NAME: &'static str = "chat";

    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_are_found_replaced_and_removed_by_concrete_type() {
        let mut extensions = Extensions::new();
        extensions.insert(ChatExtension {
            include_usage: false,
        });
        assert_eq!(
            extensions.insert(ChatExtension {
                include_usage: true
            }),
            Some(ChatExtension {
                include_usage: false
            })
        );
        assert_eq!(
            extensions.get::<ChatExtension>(),
            Some(&ChatExtension {
                include_usage: true
            })
        );
        assert_eq!(
            extensions.remove::<ChatExtension>(),
            Some(ChatExtension {
                include_usage: true
            })
        );
        assert!(extensions.is_empty());
    }

    #[test]
    fn clones_compare_by_extension_value() {
        let mut first = Extensions::new();
        first.insert(ChatExtension {
            include_usage: true,
        });
        let mut second = Extensions::new();
        second.insert(ChatExtension {
            include_usage: true,
        });
        assert_eq!(first, second);
        assert_eq!(first, first.clone());

        second.insert(ChatExtension {
            include_usage: false,
        });
        assert_ne!(first, second);
    }

    #[test]
    fn normalized_serialization_round_trips_known_extensions() {
        let mut extensions = Extensions::new();
        extensions.insert(ChatExtension {
            include_usage: true,
        });
        let value = serde_json::to_value(&extensions).unwrap();
        assert_eq!(value, serde_json::json!({"chat":{"include_usage":true}}));
        assert_eq!(
            serde_json::from_value::<Extensions>(value).unwrap(),
            extensions
        );
    }

    #[test]
    fn normalized_serialization_round_trips_unknown_extensions() {
        let value = serde_json::json!({
            "future": {"number": 42, "values": [null, true, "text"]}
        });
        let extensions = serde_json::from_value::<Extensions>(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&extensions).unwrap(), value);
        assert_eq!(
            serde_json::from_value::<Extensions>(value).unwrap(),
            extensions
        );
    }
}
