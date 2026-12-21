//! Enterprise Team RBAC (`Owner` / `Admin` / `Member`) & Fixed Asset Bindings
//! (`TencentDB-Agent-Memory`-inspired, pure `std` Rust, zero external crates).
//!
//! Complements per-node [`crate::model::AccessPolicy`] with:
//! - Multi-tenant **Teams** with role hierarchy (`Owner` > `Admin` > `Member`),
//! - Team-level visibility (`team:<team_id>` in `AccessPolicy::allowed_agents` or
//!   `extra_frontmatter["team_id"]` / shared `NodeSet`s),
//! - **Fixed Asset Bindings** equipping specific `agent_id`s with curated `NodeSet`s,
//!   pinned `Skill` nodes, and code-graph `project_scope`s.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::model::{NodeId, Timestamp};

/// Role of a user or agent within an enterprise [`TeamRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TeamRole {
    /// Read/write shared team assets and query team-scoped memories.
    Member,
    /// Manage team members (`Member`/`Admin`), share `NodeSet`s, and bind agent assets.
    Admin,
    /// Full team governance including granting/revoking `Owner` status.
    Owner,
}

impl TeamRole {
    /// Canonical lowercase string tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Member => "member",
            Self::Admin => "admin",
            Self::Owner => "owner",
        }
    }

    /// Parses `"owner"`, `"admin"`, or `"member"`.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "owner" => Some(Self::Owner),
            "admin" => Some(Self::Admin),
            "member" => Some(Self::Member),
            _ => None,
        }
    }

    /// Returns `true` when this role may add/remove non-owner members and bind fixed assets.
    #[must_use]
    pub const fn can_manage_members(self) -> bool {
        matches!(self, Self::Owner | Self::Admin)
    }

    /// Returns `true` when this role may assign or modify `Owner` membership.
    #[must_use]
    pub const fn can_manage_owners(self) -> bool {
        matches!(self, Self::Owner)
    }
}

/// Governance record for a multi-agent team.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamRecord {
    /// Canonical lowercase team slug (e.g., `"platform-eng"`).
    pub team_id: String,
    /// Human-readable team display name.
    pub name: String,
    /// Map of normalized `member_id -> TeamRole`.
    pub members: BTreeMap<String, TeamRole>,
    /// Curated `NodeSet` names shared with every member of this team.
    pub shared_node_sets: BTreeSet<String>,
    /// Creation timestamp.
    pub created_at: Timestamp,
}

impl TeamRecord {
    /// Serializes this team record to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut members_obj = BTreeMap::new();
        for (member, role) in &self.members {
            members_obj.insert(member.clone(), JsonValue::String(role.as_str().to_string()));
        }
        JsonValue::object(vec![
            ("team_id", JsonValue::String(self.team_id.clone())),
            ("name", JsonValue::String(self.name.clone())),
            ("members", JsonValue::Object(members_obj)),
            (
                "shared_node_sets",
                JsonValue::Array(
                    self.shared_node_sets
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "created_at",
                JsonValue::Number(self.created_at.raw() as f64),
            ),
        ])
    }

    /// Parses a [`TeamRecord`] from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let team_id = normalize_id(v.field("team_id")?.as_str()?);
        if team_id.is_empty() {
            return None;
        }
        let name = v
            .field("name")
            .and_then(JsonValue::as_str)
            .unwrap_or(&team_id)
            .to_string();
        let mut members = BTreeMap::new();
        if let Some(JsonValue::Object(obj)) = v.field("members") {
            for (k, rv) in obj {
                if let Some(role) = rv.as_str().and_then(TeamRole::parse_str) {
                    let norm = normalize_id(k);
                    if !norm.is_empty() {
                        members.insert(norm, role);
                    }
                }
            }
        }
        let mut shared_node_sets = BTreeSet::new();
        if let Some(arr) = v.field("shared_node_sets").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let norm = normalize_id(s);
                    if !norm.is_empty() {
                        shared_node_sets.insert(norm);
                    }
                }
            }
        }
        let created_at = Timestamp::new(
            v.field("created_at")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        );
        Some(Self {
            team_id,
            name,
            members,
            shared_node_sets,
            created_at,
        })
    }
}

/// Curated fixed-asset equipment binding for a specific agent (`TencentDB` Fixed Asset Binding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedAssetBinding {
    /// Normalized agent identifier (e.g., `"deploy-bot"`).
    pub agent_id: String,
    /// Optional governing team ID.
    pub team_id: Option<String>,
    /// Curated `NodeSet` collections permanently equipped to this agent.
    pub bound_node_sets: BTreeSet<String>,
    /// Explicit skill/workflow node IDs equipped to this agent.
    pub bound_skill_ids: BTreeSet<NodeId>,
    /// Explicit code-graph `project_scope`s equipped to this agent.
    pub bound_project_scopes: BTreeSet<String>,
    /// Last modification timestamp.
    pub updated_at: Timestamp,
}

impl FixedAssetBinding {
    /// Serializes this binding to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("agent_id", JsonValue::String(self.agent_id.clone())),
            (
                "team_id",
                self.team_id
                    .as_ref()
                    .map_or(JsonValue::Null, |t| JsonValue::String(t.clone())),
            ),
            (
                "bound_node_sets",
                JsonValue::Array(
                    self.bound_node_sets
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "bound_skill_ids",
                JsonValue::Array(
                    self.bound_skill_ids
                        .iter()
                        .map(|id| JsonValue::Number(id.raw() as f64))
                        .collect(),
                ),
            ),
            (
                "bound_project_scopes",
                JsonValue::Array(
                    self.bound_project_scopes
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "updated_at",
                JsonValue::Number(self.updated_at.raw() as f64),
            ),
        ])
    }

    /// Parses a [`FixedAssetBinding`] from JSON.
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let agent_id = normalize_id(v.field("agent_id")?.as_str()?);
        if agent_id.is_empty() {
            return None;
        }
        let team_id = v
            .field("team_id")
            .and_then(JsonValue::as_str)
            .map(normalize_id)
            .filter(|s| !s.is_empty());
        let bound_node_sets = v
            .field("bound_node_sets")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(normalize_id)
                    .filter(|s| !s.is_empty())
                    .collect()
            });
        let bound_skill_ids = v
            .field("bound_skill_ids")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_u64)
                    .map(NodeId)
                    .collect()
            });
        let bound_project_scopes = v
            .field("bound_project_scopes")
            .and_then(JsonValue::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(normalize_id)
                    .filter(|s| !s.is_empty())
                    .collect()
            });
        let updated_at = Timestamp::new(
            v.field("updated_at")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        );
        Some(Self {
            agent_id,
            team_id,
            bound_node_sets,
            bound_skill_ids,
            bound_project_scopes,
            updated_at,
        })
    }
}

/// Persisted registry of enterprise teams, role memberships, and fixed agent asset bindings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TeamRegistry {
    /// Teams keyed by normalized `team_id`.
    pub teams: BTreeMap<String, TeamRecord>,
    /// Fixed asset bindings keyed by normalized `agent_id`.
    pub bindings: BTreeMap<String, FixedAssetBinding>,
}

impl TeamRegistry {
    /// Creates an empty [`TeamRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if no teams or bindings exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.teams.is_empty() && self.bindings.is_empty()
    }

    /// Creates or updates a team and assigns `owner_id` as [`TeamRole::Owner`].
    pub fn create_team(
        &mut self,
        team_id: &str,
        name: &str,
        owner_id: &str,
        now: Timestamp,
    ) -> Result<&TeamRecord> {
        let tid = normalize_id(team_id);
        let owner = normalize_id(owner_id);
        if tid.is_empty() || owner.is_empty() {
            return Err(WikiError::InvalidInput(
                "team_id and owner_id must be non-empty".to_string(),
            ));
        }
        let display = if name.trim().is_empty() {
            tid.clone()
        } else {
            name.trim().to_string()
        };
        let entry = self.teams.entry(tid.clone()).or_insert_with(|| TeamRecord {
            team_id: tid.clone(),
            name: display.clone(),
            members: BTreeMap::new(),
            shared_node_sets: BTreeSet::new(),
            created_at: now,
        });
        entry.name = display;
        entry.members.insert(owner, TeamRole::Owner);
        Ok(entry)
    }

    /// Adds or updates `member_id` in `team_id` with role `role`, enforcing `actor_id` RBAC.
    pub fn add_member(
        &mut self,
        team_id: &str,
        actor_id: &str,
        member_id: &str,
        role: TeamRole,
    ) -> Result<()> {
        let tid = normalize_id(team_id);
        let actor = normalize_id(actor_id);
        let member = normalize_id(member_id);
        let team = self
            .teams
            .get_mut(&tid)
            .ok_or_else(|| WikiError::InvalidInput(format!("team `{tid}` not found")))?;
        let actor_role = team.members.get(&actor).copied().ok_or_else(|| {
            WikiError::InvalidInput(format!("actor `{actor}` is not in team `{tid}`"))
        })?;
        if !actor_role.can_manage_members() {
            return Err(WikiError::InvalidInput(format!(
                "actor `{actor}` ({}) lacks permission to manage members of `{tid}`",
                actor_role.as_str()
            )));
        }
        if role == TeamRole::Owner && !actor_role.can_manage_owners() {
            return Err(WikiError::InvalidInput(format!(
                "actor `{actor}` ({}) cannot grant Owner role in `{tid}`",
                actor_role.as_str()
            )));
        }
        if member.is_empty() {
            return Err(WikiError::InvalidInput(
                "member_id must be non-empty".to_string(),
            ));
        }
        team.members.insert(member, role);
        Ok(())
    }

    /// Removes `member_id` from `team_id`, enforcing RBAC and preventing removal of the last `Owner`.
    pub fn remove_member(
        &mut self,
        team_id: &str,
        actor_id: &str,
        member_id: &str,
    ) -> Result<bool> {
        let tid = normalize_id(team_id);
        let actor = normalize_id(actor_id);
        let member = normalize_id(member_id);
        let team = self
            .teams
            .get_mut(&tid)
            .ok_or_else(|| WikiError::InvalidInput(format!("team `{tid}` not found")))?;
        let actor_role = team.members.get(&actor).copied().ok_or_else(|| {
            WikiError::InvalidInput(format!("actor `{actor}` is not in team `{tid}`"))
        })?;
        if !actor_role.can_manage_members() {
            return Err(WikiError::InvalidInput(format!(
                "actor `{actor}` lacks permission to remove members from `{tid}`"
            )));
        }
        if let Some(&target_role) = team.members.get(&member) {
            if target_role == TeamRole::Owner {
                if !actor_role.can_manage_owners() {
                    return Err(WikiError::InvalidInput(
                        "only an Owner may remove another Owner".to_string(),
                    ));
                }
                let owner_count = team
                    .members
                    .values()
                    .filter(|&&r| r == TeamRole::Owner)
                    .count();
                if owner_count <= 1 {
                    return Err(WikiError::InvalidInput(format!(
                        "cannot remove last Owner `{member}` from team `{tid}`"
                    )));
                }
            }
            team.members.remove(&member);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Grants every member of `team_id` shared access to `node_set_name`.
    pub fn share_node_set(
        &mut self,
        team_id: &str,
        actor_id: &str,
        node_set_name: &str,
    ) -> Result<()> {
        let tid = normalize_id(team_id);
        let actor = normalize_id(actor_id);
        let set = normalize_id(node_set_name);
        let team = self
            .teams
            .get_mut(&tid)
            .ok_or_else(|| WikiError::InvalidInput(format!("team `{tid}` not found")))?;
        let actor_role = team.members.get(&actor).copied().ok_or_else(|| {
            WikiError::InvalidInput(format!("actor `{actor}` is not in team `{tid}`"))
        })?;
        if !actor_role.can_manage_members() {
            return Err(WikiError::InvalidInput(format!(
                "actor `{actor}` lacks permission to share NodeSets for `{tid}`"
            )));
        }
        if set.is_empty() {
            return Err(WikiError::InvalidInput(
                "node_set_name must be non-empty".to_string(),
            ));
        }
        team.shared_node_sets.insert(set);
        Ok(())
    }

    /// Equips `agent_id` with fixed `NodeSet`s, pinned `Skill` IDs, and `project_scope`s.
    ///
    /// When `team_id` and `actor_id` are both provided, verifies `actor_id` holds `Admin` or `Owner`
    /// privileges in `team_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_agent_assets(
        &mut self,
        agent_id: &str,
        team_id: Option<&str>,
        node_sets: &[String],
        skill_ids: &[NodeId],
        project_scopes: &[String],
        actor_id: Option<&str>,
        now: Timestamp,
    ) -> Result<&FixedAssetBinding> {
        let aid = normalize_id(agent_id);
        if aid.is_empty() {
            return Err(WikiError::InvalidInput(
                "agent_id must be non-empty".to_string(),
            ));
        }
        let norm_team = team_id.map(normalize_id).filter(|s| !s.is_empty());
        if let (Some(tid), Some(actor)) = (&norm_team, actor_id) {
            let team = self
                .teams
                .get(tid)
                .ok_or_else(|| WikiError::InvalidInput(format!("team `{tid}` not found")))?;
            let role = team
                .members
                .get(&normalize_id(actor))
                .copied()
                .ok_or_else(|| {
                    WikiError::InvalidInput(format!("actor `{actor}` is not in team `{tid}`"))
                })?;
            if !role.can_manage_members() {
                return Err(WikiError::InvalidInput(format!(
                    "actor `{actor}` lacks permission to bind assets in team `{tid}`"
                )));
            }
        }
        let entry = self
            .bindings
            .entry(aid.clone())
            .or_insert_with(|| FixedAssetBinding {
                agent_id: aid.clone(),
                team_id: norm_team.clone(),
                bound_node_sets: BTreeSet::new(),
                bound_skill_ids: BTreeSet::new(),
                bound_project_scopes: BTreeSet::new(),
                updated_at: now,
            });
        if norm_team.is_some() {
            entry.team_id = norm_team;
        }
        for s in node_sets {
            let ns = normalize_id(s);
            if !ns.is_empty() {
                entry.bound_node_sets.insert(ns);
            }
        }
        for &sid in skill_ids {
            entry.bound_skill_ids.insert(sid);
        }
        for p in project_scopes {
            let ps = normalize_id(p);
            if !ps.is_empty() {
                entry.bound_project_scopes.insert(ps);
            }
        }
        entry.updated_at = now;
        Ok(entry)
    }

    /// Returns the role of `agent_id` in `team_id`, if any.
    #[must_use]
    pub fn agent_role(&self, team_id: &str, agent_id: &str) -> Option<TeamRole> {
        let tid = normalize_id(team_id);
        let aid = normalize_id(agent_id);
        self.teams.get(&tid)?.members.get(&aid).copied()
    }

    /// Returns all teams to which `agent_id` belongs.
    #[must_use]
    pub fn teams_for_agent(&self, agent_id: &str) -> Vec<&TeamRecord> {
        let aid = normalize_id(agent_id);
        self.teams
            .values()
            .filter(|t| t.members.contains_key(&aid))
            .collect()
    }

    /// Returns the fixed asset binding for `agent_id`, if any.
    #[must_use]
    pub fn binding_for(&self, agent_id: &str) -> Option<&FixedAssetBinding> {
        self.bindings.get(&normalize_id(agent_id))
    }

    /// Returns `true` if `agent_id` belongs to a team matching `team_id` (case-insensitive).
    #[must_use]
    pub fn is_team_member(&self, team_id: &str, agent_id: &str) -> bool {
        self.agent_role(team_id, agent_id).is_some()
    }

    /// Serializes the entire [`TeamRegistry`] to deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            (
                "teams",
                JsonValue::Array(self.teams.values().map(TeamRecord::to_json).collect()),
            ),
            (
                "bindings",
                JsonValue::Array(
                    self.bindings
                        .values()
                        .map(FixedAssetBinding::to_json)
                        .collect(),
                ),
            ),
        ])
    }

    /// Deserializes a [`TeamRegistry`] from JSON (tolerant of missing fields for v1..v11 snapshots).
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Self {
        let mut reg = Self::new();
        if let Some(arr) = v.field("teams").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(team) = TeamRecord::from_json(item) {
                    reg.teams.insert(team.team_id.clone(), team);
                }
            }
        }
        if let Some(arr) = v.field("bindings").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(binding) = FixedAssetBinding::from_json(item) {
                    reg.bindings.insert(binding.agent_id.clone(), binding);
                }
            }
        }
        reg
    }
}

fn normalize_id(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn team_rbac_enforces_roles_bindings_and_json_roundtrip() {
        let mut reg = TeamRegistry::new();
        reg.create_team("core-eng", "Core Engineering", "alice", Timestamp::new(100))
            .expect("create team");
        reg.add_member("core-eng", "alice", "bob", TeamRole::Admin)
            .expect("owner adds admin");
        reg.add_member("core-eng", "bob", "charlie", TeamRole::Member)
            .expect("admin adds member");

        // Member cannot add new members; Admin cannot grant Owner.
        assert!(
            reg.add_member("core-eng", "charlie", "dave", TeamRole::Member)
                .is_err()
        );
        assert!(
            reg.add_member("core-eng", "bob", "dave", TeamRole::Owner)
                .is_err()
        );
        // Last owner cannot be removed.
        assert!(reg.remove_member("core-eng", "alice", "alice").is_err());

        reg.share_node_set("core-eng", "bob", "runbooks")
            .expect("admin shares nodeset");
        reg.bind_agent_assets(
            "deploy-bot",
            Some("core-eng"),
            &["runbooks".to_string()],
            &[NodeId(7)],
            &["payments".to_string()],
            Some("bob"),
            Timestamp::new(120),
        )
        .expect("admin binds fixed assets");

        let json = reg.to_json();
        let restored = TeamRegistry::from_json(&json);
        assert_eq!(reg, restored);
        assert_eq!(
            restored.agent_role("core-eng", "bob"),
            Some(TeamRole::Admin)
        );
        assert!(
            restored
                .binding_for("deploy-bot")
                .is_some_and(|b| b.bound_skill_ids.contains(&NodeId(7)))
        );
    }
}
