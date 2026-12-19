//! Dialectic User & Environment Modeling (`Honcho` + `Hermes` `USER.md`/`MEMORY.md`-inspired,
//! backed by Subjective Logic & bi-temporal supersession, pure `std` Rust).
//!
//! Continuously synthesizes two bounded, KV-cache-friendly Core Memory Blocks:
//! - `wiki://blocks/user_model` (capped at `1,375` chars like Hermes `USER.md`)
//! - `wiki://blocks/env_model` (capped at `2,200` chars like Hermes `MEMORY.md`)
//!
//! Unlike naive append-only notes, every preference slot carries a Subjective Logic
//! [`Opinion`] $\omega = (b, d, u, a)$:
//! - Confirming observations fuse cumulatively ($\oplus$), reducing uncertainty.
//! - Explicit user corrections cleanly supersede stale preferences (incrementing `contradiction_count`).
//! - Low-trust guesses cannot overwrite high-certainty explicit user preferences.

use std::collections::BTreeMap;

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::model::{CoreMemoryBlock, Opinion, SourceTrust, Timestamp};
use crate::retrieval::tokenizer::token_jaccard;

/// Hard character cap for `user_model` Core Memory Block (matches Hermes `USER.md`).
pub const USER_MODEL_CHAR_LIMIT: usize = 1_375;
/// Hard character cap for `env_model` Core Memory Block (matches Hermes `MEMORY.md`).
pub const ENV_MODEL_CHAR_LIMIT: usize = 2_200;

/// Single tracked dialectic belief about the user or workspace environment.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceEntry {
    /// Canonical semantic slot (e.g. `"tooling::package_manager"`, `"style::communication"`).
    pub slot: String,
    /// Current canonical statement for this slot.
    pub statement: String,
    /// Subjective Logic opinion quantifying epistemic certainty.
    pub opinion: Opinion,
    /// Cumulative number of supporting observations.
    pub evidence_count: u32,
    /// Number of times this slot shifted / contradicted an earlier value.
    pub contradiction_count: u32,
    /// `true` -> `user_model`, `false` -> `env_model`.
    pub is_user_preference: bool,
    /// Timestamp of latest observation or supersession.
    pub updated_at: Timestamp,
}

/// Outcome of observing a user or environment preference signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferenceOutcome {
    /// Newly recorded slot.
    Inserted,
    /// Existing preference confirmed via Subjective Logic cumulative fusion ($\oplus$).
    Reinforced,
    /// Existing preference cleanly superseded by higher-trust / explicit correction.
    Superseded,
    /// Incoming weak signal ignored because an established higher-certainty preference exists.
    IgnoredLowTrust,
}

/// Persistent dialectic model synthesizing user habits and workspace quirks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DialecticModel {
    entries: BTreeMap<String, PreferenceEntry>,
}

impl DialecticModel {
    /// Creates an empty dialectic user/environment model.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Iterates over all tracked preference entries in deterministic slot order.
    pub fn entries(&self) -> impl Iterator<Item = &PreferenceEntry> {
        self.entries.values()
    }

    /// Returns the total number of tracked slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no preferences have been observed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the current statement for `slot`, if present.
    #[must_use]
    pub fn get_statement(&self, slot: &str) -> Option<&str> {
        let key = normalize_slot(slot);
        self.entries.get(&key).map(|e| e.statement.as_str())
    }

    /// Looks up a full [`PreferenceEntry`] by slot.
    #[must_use]
    pub fn get(&self, slot: &str) -> Option<&PreferenceEntry> {
        self.entries.get(&normalize_slot(slot))
    }

    /// Restores a serialized [`PreferenceEntry`] (snapshot loader).
    pub fn insert_restored(&mut self, entry: PreferenceEntry) {
        self.entries.insert(normalize_slot(&entry.slot), entry);
    }

    /// Directly sets or clears a raw statement for `slot` (used by ledger approve/rollback).
    pub fn set_raw_statement(&mut self, slot: &str, statement: &str, now: Timestamp) {
        let key = normalize_slot(slot);
        let trimmed = statement.trim();
        if trimmed.is_empty() {
            self.entries.remove(&key);
            return;
        }
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.statement = trimmed.to_string();
            existing.updated_at = now;
        } else {
            self.entries.insert(
                key.clone(),
                PreferenceEntry {
                    slot: key,
                    statement: trimmed.to_string(),
                    opinion: Opinion::from_source(SourceTrust::HumanSpec, 0.90),
                    evidence_count: 1,
                    contradiction_count: 0,
                    is_user_preference: true,
                    updated_at: now,
                },
            );
        }
    }

    /// Observes a user preference or explicit correction with Subjective Logic belief revision.
    pub fn observe_user_preference(
        &mut self,
        slot: &str,
        statement: &str,
        trust: SourceTrust,
        is_explicit_correction: bool,
        now: Timestamp,
    ) -> PreferenceOutcome {
        self.observe_inner(slot, statement, trust, is_explicit_correction, true, now)
    }

    /// Observes a workspace / environment convention or quirk with Subjective Logic belief revision.
    pub fn observe_env_convention(
        &mut self,
        slot: &str,
        statement: &str,
        trust: SourceTrust,
        is_explicit_correction: bool,
        now: Timestamp,
    ) -> PreferenceOutcome {
        self.observe_inner(slot, statement, trust, is_explicit_correction, false, now)
    }

    fn observe_inner(
        &mut self,
        slot: &str,
        statement: &str,
        trust: SourceTrust,
        is_explicit_correction: bool,
        is_user_preference: bool,
        now: Timestamp,
    ) -> PreferenceOutcome {
        let key = normalize_slot(slot);
        let clean = statement.trim().to_string();
        if clean.is_empty() {
            return PreferenceOutcome::IgnoredLowTrust;
        }
        let conf = if is_explicit_correction { 0.95 } else { 0.78 };
        let incoming = Opinion::from_source(trust, conf);

        if let Some(existing) = self.entries.get_mut(&key) {
            let same = existing.statement.eq_ignore_ascii_case(&clean)
                || token_jaccard(&existing.statement, &clean) >= 0.72;
            if same {
                existing.opinion = existing.opinion.cumulative_fuse(incoming);
                existing.evidence_count = existing.evidence_count.saturating_add(1);
                if clean.len() > existing.statement.len() && clean.len() <= 180 {
                    existing.statement = clean;
                }
                existing.updated_at = now;
                return PreferenceOutcome::Reinforced;
            }
            // Conflicting preference on same slot!
            let existing_p = existing.opinion.projected_probability();
            let incoming_p = incoming.projected_probability();
            if is_explicit_correction || incoming_p >= existing_p + 0.05 {
                existing.statement = clean;
                existing.opinion = incoming;
                existing.evidence_count = 1;
                existing.contradiction_count = existing.contradiction_count.saturating_add(1);
                existing.is_user_preference = is_user_preference;
                existing.updated_at = now;
                return PreferenceOutcome::Superseded;
            }
            existing.contradiction_count = existing.contradiction_count.saturating_add(1);
            return PreferenceOutcome::IgnoredLowTrust;
        }

        self.entries.insert(
            key.clone(),
            PreferenceEntry {
                slot: key,
                statement: clean,
                opinion: incoming,
                evidence_count: 1,
                contradiction_count: 0,
                is_user_preference,
                updated_at: now,
            },
        );
        PreferenceOutcome::Inserted
    }

    /// Renders either the bounded user profile (`user_only = true`) or environment model
    /// (`user_only = false`) strictly within `char_limit`, prioritizing highest epistemic certainty.
    #[must_use]
    pub fn render_bounded(&self, user_only: bool, char_limit: usize) -> String {
        let mut items: Vec<&PreferenceEntry> = self
            .entries
            .values()
            .filter(|e| e.is_user_preference == user_only)
            .collect();
        items.sort_by(|a, b| {
            b.opinion
                .projected_probability()
                .total_cmp(&a.opinion.projected_probability())
                .then_with(|| b.evidence_count.cmp(&a.evidence_count))
                .then_with(|| a.slot.cmp(&b.slot))
        });

        let mut out = String::new();
        for item in items {
            let line = format!(
                "- [{}] {} (p={:.2}, n={})\n",
                item.slot,
                item.statement,
                item.opinion.projected_probability(),
                item.evidence_count
            );
            if out.chars().count() + line.chars().count() > char_limit {
                break;
            }
            out.push_str(&line);
        }
        out.trim_end().to_string()
    }
}

/// Summary returned by [`sync_dialectic_blocks`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DialecticSyncReport {
    /// Characters written to `wiki://blocks/user_model` (`0` if empty).
    pub user_model_chars: usize,
    /// Characters written to `wiki://blocks/env_model` (`0` if empty).
    pub env_model_chars: usize,
    /// Total preference entries represented.
    pub total_entries: usize,
}

/// Materializes `store.dialectic_model()` into bounded, KV-prefix-pinned Core Memory Blocks
/// (`user_model` capped at `1,375` chars and `env_model` capped at `2,200` chars).
pub fn sync_dialectic_blocks(
    store: &mut HypergraphStore,
    now: Timestamp,
) -> Result<DialecticSyncReport> {
    let user_text = store
        .dialectic_model()
        .render_bounded(true, USER_MODEL_CHAR_LIMIT);
    let env_text = store
        .dialectic_model()
        .render_bounded(false, ENV_MODEL_CHAR_LIMIT);
    let total_entries = store.dialectic_model().len();

    if !user_text.is_empty() {
        upsert_dialectic_block(
            store,
            "user_model",
            "Dialectic user preferences & style profile (Subjective Logic)",
            &user_text,
            USER_MODEL_CHAR_LIMIT,
            now,
        )?;
    }
    if !env_text.is_empty() {
        upsert_dialectic_block(
            store,
            "env_model",
            "Dialectic workspace conventions & environment quirks",
            &env_text,
            ENV_MODEL_CHAR_LIMIT,
            now,
        )?;
    }

    Ok(DialecticSyncReport {
        user_model_chars: user_text.chars().count(),
        env_model_chars: env_text.chars().count(),
        total_entries,
    })
}

fn upsert_dialectic_block(
    store: &mut HypergraphStore,
    label: &str,
    description: &str,
    value: &str,
    limit_chars: usize,
    now: Timestamp,
) -> Result<()> {
    if let Some(existing) = store.block(label) {
        if existing.value == value {
            // Byte-identical: preserve CAS version and avoid unnecessary revision/cache churn!
            return Ok(());
        }
        let validated = CoreMemoryBlock::new(label, description, value, limit_chars, now)?;
        let mut updated = existing.clone();
        updated.value = validated.value;
        updated.version = existing.version.saturating_add(1);
        updated.updated_at = now;
        store.upsert_block(updated);
    } else {
        let blk = CoreMemoryBlock::new(label, description, value, limit_chars, now)?;
        store.upsert_block(blk);
    }
    Ok(())
}

fn normalize_slot(slot: &str) -> String {
    let clean = slot.trim().to_ascii_lowercase().replace(' ', "_");
    if clean.is_empty() {
        "preference::general".to_string()
    } else {
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialectic_model_fuses_confirmations_supersedes_corrections_and_blocks_weak_overwrites() {
        let mut model = DialecticModel::new();
        let o1 = model.observe_user_preference(
            "tooling::package_manager",
            "Always use bun instead of npm.",
            SourceTrust::HumanSpec,
            true,
            Timestamp(10),
        );
        assert_eq!(o1, PreferenceOutcome::Inserted);
        let u1 = model
            .get("tooling::package_manager")
            .expect("e")
            .opinion
            .uncertainty;

        // Weak agent rumor tries to overwrite explicit user preference -> blocked!
        let o2 = model.observe_user_preference(
            "tooling::package_manager",
            "Use yarn classic.",
            SourceTrust::Unverified,
            false,
            Timestamp(20),
        );
        assert_eq!(o2, PreferenceOutcome::IgnoredLowTrust);
        assert!(
            model
                .get_statement("tooling::package_manager")
                .expect("s")
                .contains("bun")
        );

        // Confirmation shrinks uncertainty via Subjective Logic fusion.
        let o3 = model.observe_user_preference(
            "tooling::package_manager",
            "Always use bun instead of npm.",
            SourceTrust::HumanSpec,
            false,
            Timestamp(30),
        );
        assert_eq!(o3, PreferenceOutcome::Reinforced);
        let u2 = model
            .get("tooling::package_manager")
            .expect("e")
            .opinion
            .uncertainty;
        assert!(u2 < u1);

        // Explicit user correction cleanly supersedes old preference!
        let o4 = model.observe_user_preference(
            "tooling::package_manager",
            "Switched to cargo exclusively for this workspace.",
            SourceTrust::HumanSpec,
            true,
            Timestamp(40),
        );
        assert_eq!(o4, PreferenceOutcome::Superseded);
        assert!(
            model
                .get_statement("tooling::package_manager")
                .expect("s")
                .contains("cargo")
        );
    }
}
