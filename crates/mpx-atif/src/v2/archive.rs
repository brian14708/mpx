//! Collect only typed, local payload references. Never look up arbitrary
//! strings in extensions, or fetch an external URL during export.
use std::collections::BTreeMap;

use mpx_model::BlobReference;
use sha2::{Digest as _, Sha256};

use super::wire::{
    Action, AgentMetadata, AtifEventsDocument, AtifTrajectoriesDocument, EnvironmentDefinition,
    MediaSource, ModifiedFields, Step,
};
use crate::{Error, Result};

pub(super) type Digest = [u8; 32];

pub(super) fn verify(name: &str, bytes: &[u8]) -> Result<Digest> {
    let digest = Sha256::digest(bytes).into();
    if BlobReference::sha256_path(&digest) != name {
        return Err(Error::Invalid(format!("blob digest does not match {name}")));
    }
    Ok(digest)
}

#[derive(Default)]
pub(super) struct Payloads {
    digests: BTreeMap<Digest, Option<u64>>,
    relative: Vec<(String, BlobReference)>,
}

impl Payloads {
    pub(super) fn collect(
        doc: &AtifTrajectoriesDocument,
        events: Option<&AtifEventsDocument>,
    ) -> Result<Self> {
        super::consolidate::trajectory_owners(events, Some(doc))?;
        let mut blobs = Self::default();
        for entry in &doc.trajectories {
            let t = &entry.trajectory;
            blobs.metadata(t.agent.as_ref(), &t.environments, &t.modified_fields)?;
            for step in &entry.steps {
                blobs.step(step)?;
            }
        }
        if let Some(events) = events {
            for row in &events.events {
                if let Some(t) = &row.event.trajectory {
                    blobs.metadata(
                        t.agent.as_ref(),
                        t.environments.as_deref().unwrap_or_default(),
                        &t.modified_fields,
                    )?;
                }
                if let Some(step) = &row.event.step {
                    blobs.step(step)?;
                }
                if let Some(action) = &row.event.action {
                    blobs.action(action)?;
                }
            }
        }
        Ok(blobs)
    }

    fn metadata(
        &mut self,
        agent: Option<&AgentMetadata>,
        environments: &[EnvironmentDefinition],
        fields: &ModifiedFields,
    ) -> Result<()> {
        if let Some(agent) = agent {
            self.truncated(&agent.modified_fields)?;
            for sub in agent.subagents.iter().flatten() {
                self.truncated(&sub.modified_fields)?;
            }
            for skill in agent.skills.iter().flatten() {
                if let Some(source) = &skill.source {
                    self.require(source)?;
                }
            }
        }
        for env in environments {
            if let Some(diff) = env.vcs.as_ref().and_then(|v| v.diff.as_ref()) {
                self.require(diff)?;
            }
        }
        self.truncated(fields)
    }

    fn step(&mut self, step: &Step) -> Result<()> {
        for part in &step.content {
            self.part(part.source.as_ref(), &part.modified_fields)?;
        }
        for action in &step.actions {
            self.action(action)?;
        }
        self.truncated(&step.modified_fields)
    }

    fn action(&mut self, action: &Action) -> Result<()> {
        for part in &action.output {
            self.part(part.source.as_ref(), &part.modified_fields)?;
        }
        self.truncated(&action.modified_fields)
    }

    fn part(&mut self, source: Option<&MediaSource>, fields: &ModifiedFields) -> Result<()> {
        if let Some(source) = source {
            self.require(&source.blob)?;
        }
        self.truncated(fields)
    }

    fn truncated(&mut self, fields: &ModifiedFields) -> Result<()> {
        for blob in fields
            .values()
            .filter_map(|field| field.truncation.as_ref()?.blob.as_ref())
        {
            self.require(blob)?;
        }
        Ok(())
    }

    pub(super) fn require(&mut self, blob: &BlobReference) -> Result<()> {
        if let Some(uri) = &blob.uri {
            if is_absolute_uri(uri) {
                return Ok(());
            }
            let path = super::io::archive_relative_path(uri)?;
            if path.starts_with("blobs/sha256/") {
                let mut canonical = blob.clone();
                canonical.uri = Some(path);
                return self.require_digest(&canonical);
            }
            self.relative.push((path, blob.clone()));
            return Ok(());
        }
        self.require_digest(blob)
    }

    fn require_digest(&mut self, blob: &BlobReference) -> Result<()> {
        let Some(digest) = blob
            .local_sha256()
            .map_err(|e| Error::Invalid(e.to_string()))?
        else {
            return Ok(());
        };
        let size = self.digests.entry(digest).or_default();
        if size.is_some() && blob.size_bytes.is_some() && *size != blob.size_bytes {
            return Err(Error::Invalid(format!(
                "conflicting sizes for {}",
                BlobReference::sha256_path(&digest)
            )));
        }
        *size = size.or(blob.size_bytes);
        Ok(())
    }

    pub(super) fn check_size(&self, digest: &Digest, size: usize) -> Result<()> {
        if let Some(Some(expected)) = self.digests.get(digest)
            && *expected != size as u64
        {
            return Err(Error::Invalid(format!(
                "incorrect size for {}",
                BlobReference::sha256_path(digest)
            )));
        }
        Ok(())
    }

    pub(super) fn digests(&self) -> impl Iterator<Item = &Digest> {
        self.digests.keys()
    }

    pub(super) fn check_relative<'a>(&self, get: impl Fn(&str) -> Option<&'a [u8]>) -> Result<()> {
        for (path, blob) in &self.relative {
            let bytes =
                get(path).ok_or_else(|| Error::Invalid(format!("missing archive entry {path}")))?;
            if blob
                .size_bytes
                .is_some_and(|size| size != bytes.len() as u64)
            {
                return Err(Error::Invalid(format!("incorrect size for {path}")));
            }
            if let Some(digest) = &blob.digest
                && BlobReference::sha256_urn(&Sha256::digest(bytes).into()) != *digest
            {
                return Err(Error::Invalid(format!("incorrect digest for {path}")));
            }
        }
        Ok(())
    }

    pub(super) fn missing(digest: &Digest) -> Error {
        Error::Invalid(format!(
            "missing archive blob {}",
            BlobReference::sha256_urn(digest)
        ))
    }
}

fn is_absolute_uri(uri: &str) -> bool {
    uri.split_once(':').is_some_and(|(scheme, _)| {
        let mut bytes = scheme.bytes();
        bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
    })
}
