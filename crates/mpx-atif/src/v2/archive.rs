//! Collect only typed, local payload references. Never look up arbitrary
//! strings in extensions, or fetch an external URL during export.
use std::collections::BTreeMap;

use mpx_model::BlobReference;
use sha2::{Digest as _, Sha256};

use super::wire::{
    Action, AgentMetadata, AtifEventsDocument, AtifTrajectoriesDocument, EnvironmentDefinition,
    MediaSource, Step, TruncatedFields,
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
pub(super) struct Payloads(BTreeMap<Digest, Option<u64>>);

impl Payloads {
    pub(super) fn collect(
        doc: &AtifTrajectoriesDocument,
        events: Option<&AtifEventsDocument>,
    ) -> Result<Self> {
        super::consolidate::trajectory_owners(events, Some(doc))?;
        let mut blobs = Self::default();
        for entry in &doc.trajectories {
            let t = &entry.trajectory;
            blobs.metadata(t.agent.as_ref(), &t.environments, &t.truncated_fields)?;
            for step in &entry.steps {
                blobs.step(step)?;
            }
        }
        if let Some(events) = events {
            for row in &events.events {
                if let Some(t) = &row.event.trajectory {
                    blobs.metadata(t.agent.as_ref(), &t.environments, &t.truncated_fields)?;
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
        fields: &TruncatedFields,
    ) -> Result<()> {
        if let Some(agent) = agent {
            self.truncated(&agent.truncated_fields)?;
            for sub in &agent.subagents {
                self.truncated(&sub.truncated_fields)?;
            }
            for skill in &agent.skills {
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
            self.part(part.source.as_ref(), &part.truncated_fields)?;
        }
        for action in &step.actions {
            self.action(action)?;
        }
        self.truncated(&step.truncated_fields)
    }

    fn action(&mut self, action: &Action) -> Result<()> {
        for part in &action.output {
            self.part(part.source.as_ref(), &part.truncated_fields)?;
        }
        self.truncated(&action.truncated_fields)
    }

    fn part(&mut self, source: Option<&MediaSource>, fields: &TruncatedFields) -> Result<()> {
        if let Some(source) = source {
            self.require(&source.blob)?;
        }
        self.truncated(fields)
    }

    fn truncated(&mut self, fields: &TruncatedFields) -> Result<()> {
        for blob in fields.values().filter_map(|f| f.blob.as_ref()) {
            self.require(blob)?;
        }
        Ok(())
    }

    pub(super) fn require(&mut self, blob: &BlobReference) -> Result<()> {
        let Some(digest) = blob
            .local_sha256()
            .map_err(|e| Error::Invalid(e.to_string()))?
        else {
            return Ok(());
        };
        let size = self.0.entry(digest).or_default();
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
        if let Some(Some(expected)) = self.0.get(digest)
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
        self.0.keys()
    }

    pub(super) fn missing(digest: &Digest) -> Error {
        Error::Invalid(format!(
            "missing archive blob {}",
            BlobReference::sha256_urn(digest)
        ))
    }
}
