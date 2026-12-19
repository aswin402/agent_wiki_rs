//! Project-Scoped Atomic Instincts, Confidence Decay, Cross-Project Global Promotion & Evolution
//! (inspired by `affaan-m/ecc` Continuous Learning v2.1 & Homunculus).
//!
//! Turns lightweight recurring tool/correction observations into atomic, scoped behavioral instincts:
//! - **Project Scope Isolation**: prevents habits from `project:react-ui` leaking into `project:rust-api`.
//! - **Cross-Project Promotion**: instincts independently confirmed in `>= 2` distinct projects at
//!   high confidence auto-promote from project scope to `global`.
//! - **Time-Based Confidence Decay & Contradiction Penalty**: unconfirmed instincts gently decay and
//!   auto-prune below `min_confidence` so stale workarounds never pollute context.
//! - **Instinct → Skill Evolution**: clusters `>= 3` mature instincts in a domain into a reusable
//!   `NodeKind::Skill` (`Candidate` for Pareto gate or `Active`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::model::{NodeDraft, NodeId, NodeKind, NodeStatus, SourceTrust, Timestamp};

/// Scope isolation boundary for an atomic [`Instinct`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstinctScope {
    /// Applies exclusively inside one repository/project identifier.
    Project(String),
    /// Universal engineering habit visible across all projects.
    Global,
}

impl InstinctScope {
    /// Canonical string representation (`"global"` or `"project:<id>"`).
    #[must_use]
    pub fn as_key(&self) -> String {
        match self {
            Self::Global => "global".to_string(),
            Self::Project(p) => format!("project:{p}"),
        }
    }

    /// Parses canonical scope string (`"global"` or `"project:<id>"`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Some(proj) = trimmed.strip_prefix("project:")
            && !proj.is_empty()
        {
            Self::Project(proj.to_ascii_lowercase())
        } else if trimmed.eq_ignore_ascii_case("global") || trimmed.is_empty() {
            Self::Global
        } else {
            Self::Project(trimmed.to_ascii_lowercase())
        }
    }

    /// Returns `true` when this scope is visible from `active_project` (`None` = global only).
    #[must_use]
    pub fn visible_in(&self, active_project: Option<&str>) -> bool {
        match self {
            Self::Global => true,
            Self::Project(p) => active_project.is_some_and(|ap| ap.eq_ignore_ascii_case(p)),
        }
    }
}

/// A single atomic learned behavioral pattern (`when <trigger> -> <action>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Instinct {
    /// Deterministic canonical key (`domain::slug(trigger)`).
    pub id: String,
    /// Domain cluster (e.g., `"rust"`, `"testing"`, `"git"`, `"security"`).
    pub domain: String,
    /// Trigger condition (`"when editing Cargo.toml"`).
    pub trigger: String,
    /// Concrete atomic action (`"run cargo clippy --all-targets -- -D warnings"`).
    pub action: String,
    /// Isolation scope (`Project(id)` or `Global`).
    pub scope: InstinctScope,
    /// Calibrated confidence score in `[0.0, 0.95]` (starts at `0.45`, caps at `0.90`).
    pub confidence: f64,
    /// Total positive observations.
    pub observations: u32,
    /// Total explicit contradictions.
    pub contradictions: u32,
    /// Distinct projects where this instinct was independently confirmed.
    pub observed_projects: BTreeSet<String>,
    /// Last observation or confirmation timestamp.
    pub last_seen: Timestamp,
    /// Linked evolved `Skill` node ID once graduated via [`evolve_instincts_to_skills`].
    pub evolved_skill: Option<NodeId>,
}

/// Configuration for instinct confidence decay, cross-project promotion, and skill clustering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstinctConfig {
    /// Distinct projects required for automatic promotion to [`InstinctScope::Global`].
    pub projects_for_global: usize,
    /// Minimum confidence required for global promotion.
    pub global_min_confidence: f64,
    /// Elapsed ticks constituting one decay period (default `604_800` = 1 week in seconds).
    pub decay_period_ticks: u64,
    /// Confidence lost per elapsed unconfirmed period (ECC default `0.02`).
    pub decay_per_period: f64,
    /// Confidence below which an instinct is pruned automatically.
    pub prune_threshold: f64,
    /// Minimum mature instincts in the same domain required to synthesize a `Skill`.
    pub min_cluster_size: usize,
    /// Minimum confidence for an instinct to participate in skill synthesis.
    pub mature_confidence: f64,
}

impl Default for InstinctConfig {
    fn default() -> Self {
        Self {
            projects_for_global: 2,
            global_min_confidence: 0.65,
            decay_period_ticks: 604_800,
            decay_per_period: 0.02,
            prune_threshold: 0.25,
            min_cluster_size: 3,
            mature_confidence: 0.65,
        }
    }
}

/// Outcome of observing or reinforcing an atomic instinct.
#[derive(Debug, Clone, PartialEq)]
pub struct InstinctObservationOutcome {
    /// Canonical instinct ID.
    pub instinct_id: String,
    /// Updated confidence score.
    pub confidence: f64,
    /// Current scope after observation.
    pub scope: InstinctScope,
    /// Whether this observation triggered automatic cross-project promotion to `Global`.
    pub promoted_to_global: bool,
}

/// Summary of running [`decay_and_prune_instincts`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstinctDecayReport {
    /// Number of instincts whose confidence decreased due to inactivity.
    pub decayed: usize,
    /// IDs of instincts pruned below `prune_threshold`.
    pub pruned: Vec<String>,
}

/// Summary of running [`evolve_instincts_to_skills`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstinctEvolveReport {
    /// Newly synthesized `Skill` node IDs compiled from mature instinct clusters.
    pub created_skills: Vec<NodeId>,
    /// Domains whose clusters graduated.
    pub domains_evolved: Vec<String>,
}

/// Records or reinforces an atomic instinct inside `store`, auto-promoting to `Global`
/// once independently confirmed across `>= cfg.projects_for_global` distinct projects.
pub fn observe_instinct(
    store: &mut HypergraphStore,
    project_id: &str,
    domain: &str,
    trigger: &str,
    action: &str,
    now: Timestamp,
    cfg: InstinctConfig,
) -> InstinctObservationOutcome {
    let norm_proj = project_id.trim().to_ascii_lowercase();
    let norm_domain = domain.trim().to_ascii_lowercase();
    let id = format!("{norm_domain}::{}", slugify(trigger));
    let mut promoted_to_global = false;

    let (conf, scope) = if let Some(existing) = store.instinct_mut(&id) {
        existing.observations = existing.observations.saturating_add(1);
        existing.confidence = (existing.confidence + 0.14).clamp(0.30, 0.90);
        existing.last_seen = now;
        if !action.trim().is_empty() {
            existing.action = action.trim().to_string();
        }
        if !norm_proj.is_empty() {
            existing.observed_projects.insert(norm_proj);
        }
        if existing.scope != InstinctScope::Global
            && existing.observed_projects.len() >= cfg.projects_for_global
            && existing.confidence >= cfg.global_min_confidence
        {
            existing.scope = InstinctScope::Global;
            promoted_to_global = true;
        }
        (existing.confidence, existing.scope.clone())
    } else {
        let mut projects = BTreeSet::new();
        let scope = if norm_proj.is_empty() || norm_proj == "global" {
            InstinctScope::Global
        } else {
            projects.insert(norm_proj);
            InstinctScope::Project(project_id.trim().to_ascii_lowercase())
        };
        let inst = Instinct {
            id: id.clone(),
            domain: norm_domain,
            trigger: trigger.trim().to_string(),
            action: action.trim().to_string(),
            scope: scope.clone(),
            confidence: 0.45,
            observations: 1,
            contradictions: 0,
            observed_projects: projects,
            last_seen: now,
            evolved_skill: None,
        };
        store.upsert_instinct(inst);
        (0.45, scope)
    };

    if promoted_to_global {
        store.record_log(
            now,
            "instinct-promote",
            format!("Promoted instinct `{id}` to global scope"),
            format!(
                "Confirmed across >= {} distinct projects (conf={conf:.2})",
                cfg.projects_for_global
            ),
        );
    }

    InstinctObservationOutcome {
        instinct_id: id,
        confidence: conf,
        scope,
        promoted_to_global,
    }
}

/// Applies a sharp contradiction penalty (`-0.25`) to an instinct, pruning it if below threshold.
pub fn contradict_instinct(
    store: &mut HypergraphStore,
    instinct_id: &str,
    now: Timestamp,
    cfg: InstinctConfig,
) -> Option<f64> {
    let new_conf = {
        let inst = store.instinct_mut(instinct_id)?;
        inst.contradictions = inst.contradictions.saturating_add(1);
        inst.confidence = (inst.confidence - 0.25).max(0.0);
        inst.last_seen = now;
        inst.confidence
    };
    if new_conf < cfg.prune_threshold {
        store.remove_instinct(instinct_id);
        store.record_log(
            now,
            "instinct-prune",
            format!("Pruned contradicted instinct `{instinct_id}`"),
            format!("Confidence dropped to {new_conf:.2}"),
        );
    }
    Some(new_conf)
}

/// Applies time-based unconfirmed confidence decay across all instincts, pruning stale habits.
pub fn decay_and_prune_instincts(
    store: &mut HypergraphStore,
    now: Timestamp,
    cfg: InstinctConfig,
) -> InstinctDecayReport {
    let period = cfg.decay_period_ticks.max(1);
    let mut decayed = 0_usize;
    let mut to_prune = Vec::new();

    for inst in store.instincts_mut() {
        let elapsed = now.elapsed_since(inst.last_seen);
        let periods = elapsed / period;
        if periods > 0 {
            let penalty = (periods as f64) * cfg.decay_per_period;
            inst.confidence = (inst.confidence - penalty).max(0.0);
            decayed += 1;
            if inst.confidence < cfg.prune_threshold {
                to_prune.push(inst.id.clone());
            }
        }
    }

    for id in &to_prune {
        store.remove_instinct(id);
    }

    if !to_prune.is_empty() {
        store.record_log(
            now,
            "instinct-decay",
            format!("Pruned {} stale instinct(s)", to_prune.len()),
            format!("decayed={decayed}, pruned={to_prune:?}"),
        );
    }

    InstinctDecayReport {
        decayed,
        pruned: to_prune,
    }
}

/// Returns all instincts visible inside `active_project` (`Global` + matching `Project` only),
/// ordered deterministically by descending confidence.
#[must_use]
pub fn active_instincts_for_project<'a>(
    store: &'a HypergraphStore,
    active_project: Option<&str>,
) -> Vec<&'a Instinct> {
    let mut list: Vec<&Instinct> = store
        .instincts()
        .filter(|i| i.scope.visible_in(active_project))
        .collect();
    list.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.id.cmp(&b.id))
    });
    list
}

/// Clusters `>= cfg.min_cluster_size` mature instincts in the same domain and compiles them into
/// reusable `NodeKind::Skill` nodes (staged as `Candidate` unless `auto_activate` is `true`).
pub fn evolve_instincts_to_skills(
    store: &mut HypergraphStore,
    active_project: Option<&str>,
    now: Timestamp,
    cfg: InstinctConfig,
    auto_activate: bool,
) -> InstinctEvolveReport {
    let mut groups: BTreeMap<(String, InstinctScope), Vec<Instinct>> = BTreeMap::new();
    for inst in store.instincts() {
        if inst.evolved_skill.is_none()
            && inst.confidence >= cfg.mature_confidence
            && inst.scope.visible_in(active_project)
        {
            groups
                .entry((inst.domain.clone(), inst.scope.clone()))
                .or_default()
                .push(inst.clone());
        }
    }

    let mut created_skills = Vec::new();
    let mut domains_evolved = Vec::new();

    for ((domain, scope), members) in groups {
        if members.len() < cfg.min_cluster_size {
            continue;
        }
        let title = format!("Evolved {} Skill", capitalize(&domain));
        let mut body = format!(
            "Synthesized from {} mature `{domain}` instincts (scope: `{}`):\n\n",
            members.len(),
            scope.as_key()
        );
        let mut triggers = Vec::new();
        let mut conf_sum = 0.0_f64;
        for m in &members {
            let _ = writeln!(
                body,
                "- **When:** {} → **Do:** {} _(conf {:.2}, {} obs)_",
                m.trigger, m.action, m.confidence, m.observations
            );
            triggers.push(m.trigger.clone());
            conf_sum += m.confidence;
        }
        let avg_conf = (conf_sum / members.len() as f64).clamp(0.50, 0.92);
        let mut draft = NodeDraft::new(NodeKind::Skill, title.clone(), body, now)
            .with_digest(format!(
                "Evolved {domain} playbook distilled from {} verified instincts.",
                members.len()
            ))
            .with_tags([domain.clone(), "evolved-instinct".to_string()])
            .with_triggers(triggers)
            .with_trust(SourceTrust::AgentInferred, avg_conf)
            .with_status(if auto_activate {
                NodeStatus::Active
            } else {
                NodeStatus::Candidate
            });
        if let InstinctScope::Project(ref p) = scope {
            draft = draft.with_project_scope(p.clone());
        }

        let skill_id = store.insert_raw_node(draft);
        for m in &members {
            if let Some(inst) = store.instinct_mut(&m.id) {
                inst.evolved_skill = Some(skill_id);
            }
        }
        store.record_log(
            now,
            "instinct-evolve",
            format!("Compiled `{title}` ({skill_id})"),
            format!("Synthesized from {} `{domain}` instincts", members.len()),
        );
        created_skills.push(skill_id);
        domains_evolved.push(domain);
    }

    InstinctEvolveReport {
        created_skills,
        domains_evolved,
    }
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "habit".to_string()
    } else if trimmed.len() > 40 {
        trimmed[..40].trim_matches('-').to_string()
    } else {
        trimmed.to_string()
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolates_project_instincts_promotes_global_and_evolves_skill() {
        let mut store = HypergraphStore::new();
        let cfg = InstinctConfig::default();

        // Project A observes a Rust-specific habit once (stays scoped to rust_api).
        let r1 = observe_instinct(
            &mut store,
            "rust_api",
            "rust",
            "editing cargo toml",
            "run cargo clippy --all-targets",
            Timestamp(100),
            cfg,
        );
        assert_eq!(r1.scope, InstinctScope::Project("rust_api".to_string()));
        assert!(!r1.promoted_to_global);

        // Not visible inside unrelated project `react_ui`!
        assert_eq!(
            active_instincts_for_project(&store, Some("react_ui")).len(),
            0
        );
        assert_eq!(
            active_instincts_for_project(&store, Some("rust_api")).len(),
            1
        );

        // Observe a universal testing habit across TWO distinct projects -> promotes to Global!
        let _ = observe_instinct(
            &mut store,
            "rust_api",
            "testing",
            "fixing regression bug",
            "add failing unit test first",
            Timestamp(110),
            cfg,
        );
        let _ = observe_instinct(
            &mut store,
            "rust_api",
            "testing",
            "fixing regression bug",
            "add failing unit test first",
            Timestamp(120),
            cfg,
        );
        let p2 = observe_instinct(
            &mut store,
            "react_ui",
            "testing",
            "fixing regression bug",
            "add failing unit test first",
            Timestamp(130),
            cfg,
        );
        assert!(p2.promoted_to_global);
        assert_eq!(p2.scope, InstinctScope::Global);
        assert_eq!(
            active_instincts_for_project(&store, Some("go_cli")).len(),
            1
        );

        // Add 2 more mature global testing instincts -> cluster of 3 evolves into a Skill!
        for trig in ["writing api handler", "refactoring parser"] {
            for step in 0..3_u64 {
                let _ = observe_instinct(
                    &mut store,
                    "global",
                    "testing",
                    trig,
                    "verify edge cases with deterministic fixtures",
                    Timestamp(200 + step),
                    cfg,
                );
            }
        }
        let evolved =
            evolve_instincts_to_skills(&mut store, Some("rust_api"), Timestamp(250), cfg, false);
        assert_eq!(evolved.created_skills.len(), 1);
        assert_eq!(evolved.domains_evolved, vec!["testing".to_string()]);
    }
}
