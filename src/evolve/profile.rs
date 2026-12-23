//! Dual `Static` vs `Dynamic` Always-On Context Profile (`supermemoryai/supermemory`-inspired,
//! 100% pure-`std` Rust).
//!
//! Automatically compiles any scoped namespace (`project_scope`, `agent_id`) into two strictly
//! disjoint, KV-cache-friendly live profile buckets:
//! - **`profile.static`:** Durable long-term identity, architecture invariants, high-certainty
//!   preferences (`DialecticModel`, `MemoryCategory::Profile|Preference|Entity`, `immutable`
//!   facts, `ActivationL3` crystallized memories). Stable across turns so it sits inside the
//!   cached system prefix!
//! - **`profile.dynamic`:** Rolling short-term active focus within `dynamic_window_secs`
//!   (`WorkingL1` items, recent `Event`/`Case` observations, recently accessed or created notes,
//!   recent episode focus) ranked by exponential recency decay $e^{-\Delta t / \tau}$. Sits in
//!   the live zone right before the user's current turn so historical KV prefixes stay byte-exact!

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::error::Result;
use crate::graph::HypergraphStore;
use crate::io::json::JsonValue;
use crate::model::node::estimate_tokens;
use crate::model::{
    CoreMemoryBlock, MemoryCategory, MemoryTier, NodeId, NodeKind, NodeStatus, Timestamp,
};
use crate::retrieval::tokenizer::token_jaccard;

/// Default rolling window for `profile.dynamic` active focus (`48 hours` in seconds).
pub const DEFAULT_DYNAMIC_WINDOW_SECS: u64 = 48 * 3600;
/// Core Memory Block label for the compiled static profile (`wiki://blocks/profile_static`).
pub const STATIC_PROFILE_BLOCK_LABEL: &str = "profile_static";
/// Core Memory Block label for the compiled dynamic profile (`wiki://blocks/profile_dynamic`).
pub const DYNAMIC_PROFILE_BLOCK_LABEL: &str = "profile_dynamic";

/// Profile bucket assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileBucket {
    /// Durable long-term identity, conventions, and invariants (stable KV-cache prefix).
    Static,
    /// Rolling short-term active tasks, incidents, and current focus (live-zone context).
    Dynamic,
}

impl ProfileBucket {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Dynamic => "dynamic",
        }
    }
}

/// Configuration for [`build_static_dynamic_profile`].
#[derive(Debug, Clone)]
pub struct StaticDynamicProfileConfig {
    /// Optional project scope filter (`None` = global + all visible; `Some(p)` = global + `p`).
    pub project_scope: Option<String>,
    /// Optional RBAC requesting agent ID.
    pub agent_id: Option<String>,
    /// Rolling time window (seconds) classifying recent ephemeral activity into `Dynamic`.
    pub dynamic_window_secs: u64,
    /// Maximum bullets in `profile.static` (default `12`).
    pub max_static_bullets: usize,
    /// Maximum bullets in `profile.dynamic` (default `8`).
    pub max_dynamic_bullets: usize,
    /// Maximum total character budget for rendered static section (default `1_600`).
    pub static_char_limit: usize,
    /// Maximum total character budget for rendered dynamic section (default `1_200`).
    pub dynamic_char_limit: usize,
    /// Minimum cosine/Jaccard dedup threshold to suppress near-duplicate bullets (default `0.78`).
    pub dedup_jaccard: f64,
}

impl Default for StaticDynamicProfileConfig {
    fn default() -> Self {
        Self {
            project_scope: None,
            agent_id: None,
            dynamic_window_secs: DEFAULT_DYNAMIC_WINDOW_SECS,
            max_static_bullets: 12,
            max_dynamic_bullets: 8,
            static_char_limit: 1_600,
            dynamic_char_limit: 1_200,
            dedup_jaccard: 0.78,
        }
    }
}

/// Single curated fact/activity bullet inside `profile.static` or `profile.dynamic`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileBullet {
    /// Bucket classification (`Static` or `Dynamic`).
    pub bucket: ProfileBucket,
    /// Concise single-line summary statement.
    pub text: String,
    /// Source node ID if grounded in a hypergraph node (`None` for `DialecticModel` / `Episode`).
    pub source_node: Option<NodeId>,
    /// Provenance origin tag (`"dialectic"`, `"immutable"`, `"activation_l3"`, `"working_l1"`, `"recent_event"`, `"episode"`).
    pub origin: String,
    /// Ranking priority score in `(0.0, 2.0]`.
    pub score: f64,
    /// Last reinforcement / observation timestamp.
    pub observed_at: Timestamp,
}

impl ProfileBullet {
    /// Serializes this bullet to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut fields = vec![
            (
                "bucket",
                JsonValue::String(self.bucket.as_str().to_string()),
            ),
            ("text", JsonValue::String(self.text.clone())),
            ("origin", JsonValue::String(self.origin.clone())),
            ("score", JsonValue::Number(self.score)),
            (
                "observed_at",
                JsonValue::Number(self.observed_at.raw() as f64),
            ),
        ];
        if let Some(nid) = self.source_node {
            fields.push(("source_node", JsonValue::Number(nid.raw() as f64)));
        }
        JsonValue::object(fields)
    }
}

/// Compiled dual-bucket `Static` + `Dynamic` always-on context profile.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticDynamicProfile {
    /// Scope identifier (`"global"` or project name).
    pub namespace: String,
    /// Reference timestamp when compiled.
    pub compiled_at: Timestamp,
    /// Rolling window duration (seconds) used for `Dynamic` classification.
    pub dynamic_window_secs: u64,
    /// Durable long-term facts (stable prefix).
    pub static_facts: Vec<ProfileBullet>,
    /// Short-term rolling activity focus (live zone).
    pub dynamic_context: Vec<ProfileBullet>,
    /// Rendered stable `[STATIC PROFILE]` block.
    pub rendered_static: String,
    /// Rendered rolling `[DYNAMIC CONTEXT]` block.
    pub rendered_dynamic: String,
    /// Estimated token cost of `rendered_static`.
    pub static_tokens: usize,
    /// Estimated token cost of `rendered_dynamic`.
    pub dynamic_tokens: usize,
}

impl StaticDynamicProfile {
    /// Renders both sections combined for inspection or single-block prompt injection.
    #[must_use]
    pub fn render_combined(&self) -> String {
        let mut out = String::new();
        if !self.rendered_static.is_empty() {
            out.push_str(&self.rendered_static);
        }
        if !self.rendered_dynamic.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&self.rendered_dynamic);
        }
        out
    }

    /// Serializes the compiled profile to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("namespace", JsonValue::String(self.namespace.clone())),
            (
                "compiled_at",
                JsonValue::Number(self.compiled_at.raw() as f64),
            ),
            (
                "dynamic_window_secs",
                JsonValue::Number(self.dynamic_window_secs as f64),
            ),
            (
                "static",
                JsonValue::Array(
                    self.static_facts
                        .iter()
                        .map(ProfileBullet::to_json)
                        .collect(),
                ),
            ),
            (
                "dynamic",
                JsonValue::Array(
                    self.dynamic_context
                        .iter()
                        .map(ProfileBullet::to_json)
                        .collect(),
                ),
            ),
            (
                "static_tokens",
                JsonValue::Number(self.static_tokens as f64),
            ),
            (
                "dynamic_tokens",
                JsonValue::Number(self.dynamic_tokens as f64),
            ),
            (
                "rendered_static",
                JsonValue::String(self.rendered_static.clone()),
            ),
            (
                "rendered_dynamic",
                JsonValue::String(self.rendered_dynamic.clone()),
            ),
        ])
    }
}

/// Compiles the strictly disjoint `Static` vs `Dynamic` always-on context profile for `store` at `now`.
#[must_use]
pub fn build_static_dynamic_profile(
    store: &HypergraphStore,
    now: Timestamp,
    cfg: &StaticDynamicProfileConfig,
) -> StaticDynamicProfile {
    let window = cfg.dynamic_window_secs.max(1);
    let tau = (window as f64 * 0.5).max(1.0);
    let namespace = cfg
        .project_scope
        .clone()
        .unwrap_or_else(|| "global".to_string());

    let mut static_candidates: Vec<ProfileBullet> = Vec::new();
    let mut dynamic_candidates: Vec<ProfileBullet> = Vec::new();

    // 1. High-certainty `DialecticModel` preferences always anchor `profile.static`.
    for entry in store.dialectic_model().entries() {
        let cert = entry.opinion.projected_probability() * (1.0 - 0.5 * entry.opinion.uncertainty);
        if cert >= 0.45 && !entry.statement.trim().is_empty() {
            let prefix = if entry.is_user_preference {
                "user"
            } else {
                "env"
            };
            static_candidates.push(ProfileBullet {
                bucket: ProfileBucket::Static,
                text: clean_single_line(
                    &format!("[{prefix}:{}] {}", entry.slot, entry.statement),
                    180,
                ),
                source_node: None,
                origin: "dialectic".to_string(),
                score: (1.15 * cert + 0.08 * f64::from(entry.evidence_count.min(5))).min(1.95),
                observed_at: entry.updated_at,
            });
        }
    }

    // 2. Active, RBAC-allowed, non-expired, non-forgotten hypergraph nodes partitioned algorithmically.
    for node in store.nodes() {
        if node.status != NodeStatus::Active {
            continue;
        }
        if !node.temporal.is_valid_at(now) || node.temporal.tx_to.is_some() {
            continue;
        }
        if node.is_expired_at(now) || node.is_forgotten_at(now) {
            continue;
        }
        if !node.access.can_read(cfg.agent_id.as_deref()) {
            continue;
        }
        if let Some(ref active_proj) = cfg.project_scope
            && let Some(ref np) = node.project_scope
            && np != active_proj
        {
            continue;
        }
        if node.kind == NodeKind::Episode || node.kind == NodeKind::RawSource {
            continue;
        }
        // Skip bulk auto-extracted code symbols (`const`/`struct`/`fn`) from cluttering
        // profile buckets unless explicitly tagged with a memory category, tier, or immutable lock.
        if node.kind == NodeKind::Entity
            && node.source_loc.is_some()
            && node.memory_category.is_none()
            && node.memory_tier == MemoryTier::LongTermL2
            && !node.immutable
        {
            continue;
        }

        let last_access = node
            .actr
            .accesses
            .iter()
            .copied()
            .max()
            .unwrap_or(node.temporal.tx_from);
        let age_since_created = now.raw().saturating_sub(node.temporal.tx_from.raw());
        let age_since_access = now.raw().saturating_sub(last_access.raw());
        let access_span = last_access
            .raw()
            .saturating_sub(node.temporal.tx_from.raw());
        let belief = node.opinion.projected_probability();
        let snippet = node_profile_line(node);

        let is_ephemeral_hint = node.memory_tier == MemoryTier::WorkingL1
            || node.expires_at.is_some()
            || node.forget_after.is_some()
            || matches!(
                node.memory_category,
                Some(MemoryCategory::Event | MemoryCategory::Case)
            );
        let is_human_durable_spec = !is_ephemeral_hint
            && matches!(node.kind, NodeKind::WikiPage | NodeKind::Fact)
            && matches!(
                node.source_trust,
                crate::model::SourceTrust::HumanSpec | crate::model::SourceTrust::VerifiedTest
            )
            && belief >= 0.78;

        let is_explicit_static = node.immutable
            || node.memory_tier == MemoryTier::ActivationL3
            || matches!(
                node.memory_category,
                Some(MemoryCategory::Profile | MemoryCategory::Preference | MemoryCategory::Entity)
            )
            || is_human_durable_spec
            || (!is_ephemeral_hint && access_span >= window && belief >= 0.72);

        let is_explicit_dynamic =
            is_ephemeral_hint || (age_since_created <= window && !is_explicit_static);

        if is_explicit_static {
            let durability_bonus = if node.immutable {
                0.45
            } else if node.memory_tier == MemoryTier::ActivationL3 {
                0.35
            } else if matches!(
                node.memory_category,
                Some(MemoryCategory::Profile | MemoryCategory::Preference)
            ) {
                0.30
            } else if is_human_durable_spec {
                0.22
            } else {
                0.12
            };
            let freq_bonus = (node.actr.accesses.len() as f64).ln_1p() * 0.12;
            let origin = if node.immutable {
                "immutable"
            } else if node.memory_tier == MemoryTier::ActivationL3 {
                "activation_l3"
            } else if let Some(cat) = node.memory_category {
                cat.as_str()
            } else if is_human_durable_spec {
                "human_spec"
            } else {
                "durable_fact"
            };
            static_candidates.push(ProfileBullet {
                bucket: ProfileBucket::Static,
                text: snippet,
                source_node: Some(node.id),
                origin: origin.to_string(),
                score: (belief + durability_bonus + freq_bonus).min(1.90),
                observed_at: last_access,
            });
        } else if is_explicit_dynamic && age_since_access <= window.saturating_mul(2) {
            let decay = (-(age_since_access as f64) / tau).exp();
            let tier_boost = if node.memory_tier == MemoryTier::WorkingL1 {
                0.35
            } else {
                0.15
            };
            let origin = if node.memory_tier == MemoryTier::WorkingL1 {
                "working_l1"
            } else if let Some(cat) = node.memory_category {
                cat.as_str()
            } else {
                "recent_activity"
            };
            dynamic_candidates.push(ProfileBullet {
                bucket: ProfileBucket::Dynamic,
                text: snippet,
                source_node: Some(node.id),
                origin: origin.to_string(),
                score: (0.70 * decay + 0.30 * belief + tier_boost).min(1.85),
                observed_at: last_access,
            });
        }
    }

    // 3. Recent episodes within `dynamic_window_secs` add live working-focus signals to `Dynamic`.
    for ep in store.episodes().iter().rev().take(16) {
        let age = now.raw().saturating_sub(ep.timestamp.raw());
        if age <= window && !ep.query.trim().is_empty() {
            let decay = (-(age as f64) / tau).exp();
            let status_tag = ep.outcome.as_str();
            dynamic_candidates.push(ProfileBullet {
                bucket: ProfileBucket::Dynamic,
                text: clean_single_line(&format!("Recent task ({status_tag}): {}", ep.query), 160),
                source_node: None,
                origin: "episode".to_string(),
                score: (0.85 * decay + 0.25).min(1.50),
                observed_at: ep.timestamp,
            });
        }
    }

    sort_bullets(&mut static_candidates);
    sort_bullets(&mut dynamic_candidates);

    let static_facts = select_dedup_bullets(
        static_candidates,
        cfg.max_static_bullets,
        cfg.dedup_jaccard,
        &[],
    );
    let static_node_ids: BTreeSet<NodeId> =
        static_facts.iter().filter_map(|b| b.source_node).collect();
    // Enforce strict disjointness: nothing in `static_facts` may echo into `dynamic_context`.
    let dynamic_filtered: Vec<ProfileBullet> = dynamic_candidates
        .into_iter()
        .filter(|b| {
            b.source_node
                .is_none_or(|id| !static_node_ids.contains(&id))
        })
        .collect();
    let dynamic_context = select_dedup_bullets(
        dynamic_filtered,
        cfg.max_dynamic_bullets,
        cfg.dedup_jaccard,
        &static_facts,
    );

    let rendered_static = render_bucket_section(
        "STATIC PROFILE (Durable Identity & Invariants)",
        &static_facts,
        cfg.static_char_limit,
    );
    let rendered_dynamic = render_bucket_section(
        "DYNAMIC CONTEXT (Active Rolling Focus)",
        &dynamic_context,
        cfg.dynamic_char_limit,
    );
    let static_tokens = estimate_tokens(&rendered_static);
    let dynamic_tokens = estimate_tokens(&rendered_dynamic);

    StaticDynamicProfile {
        namespace,
        compiled_at: now,
        dynamic_window_secs: window,
        static_facts,
        dynamic_context,
        rendered_static,
        rendered_dynamic,
        static_tokens,
        dynamic_tokens,
    }
}

/// Compiles [`StaticDynamicProfile`] and persists both buckets into pinned Core Memory Blocks
/// (`wiki://blocks/profile_static` and `wiki://blocks/profile_dynamic`).
pub fn sync_static_dynamic_blocks(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: &StaticDynamicProfileConfig,
) -> Result<StaticDynamicProfile> {
    let profile = build_static_dynamic_profile(store, now, cfg);

    let mut static_block = CoreMemoryBlock::new(
        STATIC_PROFILE_BLOCK_LABEL,
        "Always-on durable static profile (stable KV-cache prefix)",
        &profile.rendered_static,
        cfg.static_char_limit.max(256),
        now,
    )?;
    static_block.read_only = false;
    store.upsert_block(static_block);

    let mut dynamic_block = CoreMemoryBlock::new(
        DYNAMIC_PROFILE_BLOCK_LABEL,
        "Rolling short-term active focus context (live zone)",
        &profile.rendered_dynamic,
        cfg.dynamic_char_limit.max(256),
        now,
    )?;
    dynamic_block.read_only = false;
    store.upsert_block(dynamic_block);

    Ok(profile)
}

fn sort_bullets(bullets: &mut [ProfileBullet]) {
    bullets.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.observed_at.cmp(&a.observed_at))
            .then_with(|| a.text.cmp(&b.text))
    });
}

fn select_dedup_bullets(
    candidates: Vec<ProfileBullet>,
    limit: usize,
    dedup_jaccard: f64,
    excluded: &[ProfileBullet],
) -> Vec<ProfileBullet> {
    let mut selected: Vec<ProfileBullet> = Vec::with_capacity(limit);
    let thresh = dedup_jaccard.clamp(0.40, 0.99);
    for cand in candidates {
        if selected.len() >= limit {
            break;
        }
        let dup_excluded = excluded
            .iter()
            .any(|e| token_jaccard(&e.text, &cand.text) >= thresh);
        if dup_excluded {
            continue;
        }
        let dup_selected = selected
            .iter()
            .any(|s| token_jaccard(&s.text, &cand.text) >= thresh);
        if dup_selected {
            continue;
        }
        selected.push(cand);
    }
    selected
}

fn node_profile_line(node: &crate::model::Node) -> String {
    let digest = node.content.digest.trim();
    let title = node.title.trim();
    let raw = if digest.is_empty() || digest.eq_ignore_ascii_case(title) {
        title.to_string()
    } else if digest
        .to_ascii_lowercase()
        .starts_with(&title.to_ascii_lowercase())
    {
        digest.to_string()
    } else {
        format!("{title}: {digest}")
    };
    clean_single_line(&raw, 180)
}

fn clean_single_line(s: &str, max_chars: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut out: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(3))
            .collect();
        out.push_str("...");
        out
    }
}

fn render_bucket_section(header: &str, bullets: &[ProfileBullet], char_limit: usize) -> String {
    if bullets.is_empty() {
        return String::new();
    }
    let mut out = format!("[{header}]\n");
    for b in bullets {
        let line = match b.source_node {
            Some(nid) => format!("- [N{}] {}\n", nid.raw(), b.text),
            None => format!("- {}\n", b.text),
        };
        if out.len() + line.len() > char_limit.max(128) {
            break;
        }
        let _ = write!(out, "{line}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, SourceTrust};

    #[test]
    fn separates_static_durable_from_dynamic_rolling_context() {
        let mut store = HypergraphStore::new();
        // Durable static profile node (created long ago + Profile category + immutable)
        let static_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Build Tool Preference",
                "Always build and test Rust workspaces with forge instead of cargo.",
                Timestamp(1_000),
            )
            .with_memory_category(MemoryCategory::Profile)
            .with_immutable(true)
            .with_trust(SourceTrust::HumanSpec, 0.96),
        );
        // Ephemeral dynamic working node created 1 hour ago
        let dyn_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Active Rate-Limit Investigation",
                "Currently debugging HTTP 429 burst spikes on /v1/embeddings gateway.",
                Timestamp(996_400),
            )
            .with_memory_tier(MemoryTier::WorkingL1)
            .with_trust(SourceTrust::AgentObserved, 0.85),
        );
        // Soft-forgotten node must never leak into either bucket
        let forgotten_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Fact,
                "Forgotten Scratchpad",
                "Old temporary credential debugging note.",
                Timestamp(999_000),
            )
            .with_memory_tier(MemoryTier::WorkingL1),
        );
        store
            .soft_forget_node(forgotten_id, "user requested removal", Timestamp(999_500))
            .expect("soft forget");

        let profile = build_static_dynamic_profile(
            &store,
            Timestamp(1_000_000),
            &StaticDynamicProfileConfig::default(),
        );
        assert!(
            profile
                .static_facts
                .iter()
                .any(|b| b.source_node == Some(static_id))
        );
        assert!(
            profile
                .dynamic_context
                .iter()
                .any(|b| b.source_node == Some(dyn_id))
        );
        // Strictly disjoint + forgotten node excluded
        assert!(
            !profile
                .dynamic_context
                .iter()
                .any(|b| b.source_node == Some(static_id))
        );
        assert!(
            !profile
                .static_facts
                .iter()
                .chain(profile.dynamic_context.iter())
                .any(|b| b.source_node == Some(forgotten_id))
        );
    }
}
