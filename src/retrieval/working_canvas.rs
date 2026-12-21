//! Symbolic Short-Term Mermaid Working Canvas + 4-Layer Progressive Pyramid Drill-Down
//! (`TencentDB-Agent-Memory`-inspired, pure `std` Rust, zero external crates).
//!
//! 1. **Symbolic Working Canvas (`WorkingCanvas`)**: Compresses multi-turn debugging,
//!    tool-calling, and investigation loops into an ultra-compact Mermaid flowchart
//!    (`Goal -> ToolCall [ref:ccr_...] -> Observation -> Hypothesis -> Fix`), automatically
//!    offloading verbose raw tool logs to [`CcrCache`] while preserving 100% white-box
//!    recovery via [`WorkingCanvas::drill_down`].
//! 2. **4-Layer Progressive Pyramid (`drill_down_pyramid`)**: Deterministic bidirectional
//!    abstraction drill-down across `L3 Persona/Core -> L2 Scenario/NodeSet -> L1 Atom -> L0 Raw/CCR`
//!    with enterprise [`TeamRegistry`] RBAC + Fixed Asset Binding enforcement.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use crate::graph::{HypergraphStore, is_node_set_anchor, node_sets_of};
use crate::io::json::JsonValue;
use crate::model::node::estimate_tokens;
use crate::model::{
    AccessVisibility, EdgeKind, MemoryCategory, Node, NodeId, NodeKind, NodeStatus, TeamRegistry,
    Timestamp,
};
use crate::retrieval::compressor::{CcrCache, CompressConfig};

/// Semantic role of a step inside a [`WorkingCanvas`] Mermaid state-flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanvasNodeKind {
    /// Session objective / root task.
    Goal,
    /// Executed tool invocation or shell command.
    ToolCall,
    /// Distilled observation or error trace from a tool call.
    Observation,
    /// Diagnostic hypothesis being tested.
    Hypothesis,
    /// Architectural or tactical decision.
    Decision,
    /// Verified remediation or code fix.
    Fix,
    /// Dead-end or failed attempt preserved to prevent retry loops.
    Failure,
}

impl CanvasNodeKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Goal => "goal",
            Self::ToolCall => "tool_call",
            Self::Observation => "observation",
            Self::Hypothesis => "hypothesis",
            Self::Decision => "decision",
            Self::Fix => "fix",
            Self::Failure => "failure",
        }
    }

    /// Parses a canvas node kind string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "goal" => Self::Goal,
            "tool" | "tool_call" | "toolcall" => Self::ToolCall,
            "hyp" | "hypothesis" => Self::Hypothesis,
            "decision" => Self::Decision,
            "fix" => Self::Fix,
            "fail" | "failure" => Self::Failure,
            _ => Self::Observation,
        }
    }

    fn format_mermaid_node(self, id: &str, label: &str) -> String {
        match self {
            Self::Goal => format!("{id}([\"{label}\"])"),
            Self::ToolCall => format!("{id}[[\"{label}\"]]"),
            Self::Observation => format!("{id}[\"{label}\"]"),
            Self::Hypothesis => format!("{id}{{\"{label}\"}}"),
            Self::Decision => format!("{id}{{{{\"{label}\"}}}}"),
            Self::Fix => format!("{id}((\"{label}\"))"),
            Self::Failure => format!("{id}>\"{label}\"]"),
        }
    }
}

/// Execution status of a [`CanvasNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanvasStatus {
    /// Currently active / in flight.
    Active,
    /// Completed and verified.
    Succeeded,
    /// Failed or falsified.
    Failed,
    /// Superseded by a later step.
    Superseded,
}

impl CanvasStatus {
    /// Canonical lowercase status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Superseded => "superseded",
        }
    }

    /// Parses a status label.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ok" | "done" | "succeeded" | "pass" => Self::Succeeded,
            "fail" | "failed" | "error" => Self::Failed,
            "superseded" => Self::Superseded,
            _ => Self::Active,
        }
    }
}

/// Single symbolic step on a [`WorkingCanvas`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanvasNode {
    /// Deterministic short ID (`c1`, `c2`, ...).
    pub id: String,
    /// Semantic role in the reasoning flow.
    pub kind: CanvasNodeKind,
    /// Execution status.
    pub status: CanvasStatus,
    /// Ultra-compact one-line label rendered inside the Mermaid node.
    pub summary: String,
    /// Optional content-addressed [`CcrCache`] key holding the exact verbatim raw payload.
    pub ccr_key: Option<String>,
    /// Optional backing hypergraph node anchor (`RawSource`, `Episode`, `Fact`, etc.).
    pub linked_node_id: Option<NodeId>,
    /// Uncompressed token count of the original step payload.
    pub raw_tokens: usize,
    /// Compact token cost contributed by this symbolic node.
    pub canvas_tokens: usize,
    /// Step timestamp.
    pub recorded_at: Timestamp,
}

/// Directed causal transition between two [`CanvasNode`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanvasEdge {
    /// Source canvas node ID.
    pub from: String,
    /// Target canvas node ID.
    pub to: String,
    /// Concise causal relation label (`"runs"`, `"yields"`, `"disproves"`, `"fixes"`, `"next"`).
    pub label: String,
}

/// Lossless white-box drill-down response returned by [`WorkingCanvas::drill_down`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanvasDrillDown {
    /// Symbolic canvas step metadata.
    pub step: CanvasNode,
    /// Byte-exact recovered raw payload from [`CcrCache`], if offloaded.
    pub raw_payload: Option<String>,
    /// Linked hypergraph node title, if anchored.
    pub linked_node_title: Option<String>,
    /// Linked hypergraph node L2 body, if anchored.
    pub linked_node_body: Option<String>,
}

/// Symbolic short-term working memory canvas rendering live multi-turn sessions as Mermaid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingCanvas {
    /// Session identifier owning this working canvas.
    pub session_id: String,
    /// Concise session goal statement.
    pub goal: String,
    /// Ordered symbolic steps.
    pub nodes: Vec<CanvasNode>,
    /// Causal transition edges.
    pub edges: Vec<CanvasEdge>,
    next_seq: u32,
}

impl WorkingCanvas {
    /// Initializes a new [`WorkingCanvas`] with a root `Goal` node (`c1`).
    #[must_use]
    pub fn new(session_id: impl Into<String>, goal: impl Into<String>, now: Timestamp) -> Self {
        let session_id = session_id.into();
        let goal_str = sanitize_mermaid_label(&goal.into(), 96);
        let canvas_tokens = estimate_tokens(&goal_str).max(4);
        let root = CanvasNode {
            id: "c1".to_string(),
            kind: CanvasNodeKind::Goal,
            status: CanvasStatus::Active,
            summary: goal_str.clone(),
            ccr_key: None,
            linked_node_id: None,
            raw_tokens: canvas_tokens,
            canvas_tokens,
            recorded_at: now,
        };
        Self {
            session_id,
            goal: goal_str,
            nodes: vec![root],
            edges: Vec::new(),
            next_seq: 2,
        }
    }

    /// Appends a symbolic step to the canvas, automatically offloading verbose `raw_payload`
    /// text to `ccr` for lossless white-box drill-down.
    #[allow(clippy::too_many_arguments)]
    pub fn record_step(
        &mut self,
        ccr: &mut CcrCache,
        kind: CanvasNodeKind,
        status: CanvasStatus,
        summary: &str,
        raw_payload: Option<&str>,
        parent_id: Option<&str>,
        edge_label: Option<&str>,
        linked_node_id: Option<NodeId>,
        now: Timestamp,
    ) -> &CanvasNode {
        let id = format!("c{}", self.next_seq);
        self.next_seq += 1;

        let (ccr_key, raw_tokens, derived_summary) = if let Some(raw) = raw_payload {
            if raw.trim().is_empty() {
                (None, estimate_tokens(summary).max(4), None)
            } else {
                let compressed = ccr.compress(
                    raw,
                    &CompressConfig {
                        target_max_tokens: 120,
                        ..CompressConfig::default()
                    },
                );
                let auto_line = compressed
                    .text
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty() && !l.starts_with("---"))
                    .unwrap_or("offloaded output")
                    .to_string();
                (
                    Some(compressed.cache_key),
                    compressed.raw_tokens.max(1),
                    Some(auto_line),
                )
            }
        } else {
            (None, estimate_tokens(summary).max(4), None)
        };

        let clean_summary = if summary.trim().is_empty() {
            sanitize_mermaid_label(derived_summary.as_deref().unwrap_or(kind.as_str()), 96)
        } else {
            sanitize_mermaid_label(summary, 96)
        };
        let canvas_tokens =
            estimate_tokens(&clean_summary).max(4) + usize::from(ccr_key.is_some()) * 4;

        let auto_parent = parent_id
            .map(str::to_string)
            .or_else(|| self.nodes.last().map(|n| n.id.clone()));
        if let Some(parent) = auto_parent
            && self.nodes.iter().any(|n| n.id == parent)
        {
            let lbl = edge_label.unwrap_or_else(|| default_edge_label(kind));
            self.edges.push(CanvasEdge {
                from: parent,
                to: id.clone(),
                label: sanitize_mermaid_label(lbl, 28),
            });
        }

        self.nodes.push(CanvasNode {
            id,
            kind,
            status,
            summary: clean_summary,
            ccr_key,
            linked_node_id,
            raw_tokens,
            canvas_tokens,
            recorded_at: now,
        });
        self.nodes.last().expect("just pushed canvas node")
    }

    /// Adds an explicit causal link between two existing canvas steps.
    pub fn link(&mut self, from: &str, to: &str, label: &str) -> bool {
        if self.nodes.iter().any(|n| n.id == from) && self.nodes.iter().any(|n| n.id == to) {
            self.edges.push(CanvasEdge {
                from: from.to_string(),
                to: to.to_string(),
                label: sanitize_mermaid_label(label, 28),
            });
            true
        } else {
            false
        }
    }

    /// Cumulative uncompressed token count across all recorded steps.
    #[must_use]
    pub fn raw_tokens_total(&self) -> usize {
        self.nodes.iter().map(|n| n.raw_tokens).sum()
    }

    /// Token cost of the rendered symbolic Mermaid canvas.
    #[must_use]
    pub fn canvas_tokens_total(&self) -> usize {
        estimate_tokens(&self.render_mermaid())
    }

    /// Fraction of working-memory tokens saved in `[0.0, 1.0]`.
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        let raw = self.raw_tokens_total();
        let canvas = self.canvas_tokens_total();
        if raw == 0 || canvas >= raw {
            0.0
        } else {
            (raw - canvas) as f64 / raw as f64
        }
    }

    /// Renders this canvas as a deterministic Mermaid `flowchart TD` state graph.
    #[must_use]
    pub fn render_mermaid(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "flowchart TD");
        let _ = writeln!(
            out,
            "  %% WorkingCanvas session={} steps={} raw_tokens={}",
            self.session_id,
            self.nodes.len(),
            self.raw_tokens_total()
        );
        for node in &self.nodes {
            let label = match &node.ccr_key {
                Some(k) => format!("[{}] {} [ref:{k}]", node.kind.as_str(), node.summary),
                None => format!("[{}] {}", node.kind.as_str(), node.summary),
            };
            let _ = writeln!(out, "  {}", node.kind.format_mermaid_node(&node.id, &label));
        }
        for edge in &self.edges {
            let _ = writeln!(out, "  {} -->|{}| {}", edge.from, edge.label, edge.to);
        }
        let ok_ids: Vec<&str> = self
            .nodes
            .iter()
            .filter(|n| n.status == CanvasStatus::Succeeded)
            .map(|n| n.id.as_str())
            .collect();
        let fail_ids: Vec<&str> = self
            .nodes
            .iter()
            .filter(|n| n.status == CanvasStatus::Failed)
            .map(|n| n.id.as_str())
            .collect();
        if !ok_ids.is_empty() {
            let _ = writeln!(out, "  classDef ok fill:#dcfce7,stroke:#166534;");
            let _ = writeln!(out, "  class {} ok;", ok_ids.join(","));
        }
        if !fail_ids.is_empty() {
            let _ = writeln!(out, "  classDef fail fill:#fee2e2,stroke:#991b1b;");
            let _ = writeln!(out, "  class {} fail;", fail_ids.join(","));
        }
        out
    }

    /// White-box drill-down from any symbolic canvas node (`c2`, etc.) back to exact raw
    /// [`CcrCache`] tool output and/or anchored [`HypergraphStore`] node content.
    #[must_use]
    pub fn drill_down(
        &self,
        ccr: &mut CcrCache,
        store: Option<&HypergraphStore>,
        canvas_node_id: &str,
        filter: Option<&str>,
        line_range: Option<(usize, usize)>,
        disk_dir: Option<&Path>,
    ) -> Option<CanvasDrillDown> {
        let step = self.nodes.iter().find(|n| n.id == canvas_node_id)?.clone();
        let raw_payload = step
            .ccr_key
            .as_deref()
            .and_then(|k| ccr.retrieve(k, filter, line_range, disk_dir));
        let (linked_node_title, linked_node_body) = match (store, step.linked_node_id) {
            (Some(s), Some(nid)) => s.node(nid).map_or((None, None), |n| {
                (Some(n.title.clone()), Some(n.content.full.clone()))
            }),
            _ => (None, None),
        };
        Some(CanvasDrillDown {
            step,
            raw_payload,
            linked_node_title,
            linked_node_body,
        })
    }

    /// Serializes canvas state & telemetry to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("session_id", JsonValue::String(self.session_id.clone())),
            ("goal", JsonValue::String(self.goal.clone())),
            ("step_count", JsonValue::Number(self.nodes.len() as f64)),
            ("edge_count", JsonValue::Number(self.edges.len() as f64)),
            (
                "raw_tokens_total",
                JsonValue::Number(self.raw_tokens_total() as f64),
            ),
            (
                "canvas_tokens_total",
                JsonValue::Number(self.canvas_tokens_total() as f64),
            ),
            (
                "compression_ratio",
                JsonValue::Number(self.compression_ratio()),
            ),
            ("mermaid", JsonValue::String(self.render_mermaid())),
            (
                "nodes",
                JsonValue::Array(
                    self.nodes
                        .iter()
                        .map(|n| {
                            JsonValue::object(vec![
                                ("id", JsonValue::String(n.id.clone())),
                                ("kind", JsonValue::String(n.kind.as_str().to_string())),
                                ("status", JsonValue::String(n.status.as_str().to_string())),
                                ("summary", JsonValue::String(n.summary.clone())),
                                (
                                    "ccr_key",
                                    n.ccr_key
                                        .as_ref()
                                        .map_or(JsonValue::Null, |k| JsonValue::String(k.clone())),
                                ),
                                (
                                    "linked_node_id",
                                    n.linked_node_id.map_or(JsonValue::Null, |id| {
                                        JsonValue::Number(id.raw() as f64)
                                    }),
                                ),
                                ("raw_tokens", JsonValue::Number(n.raw_tokens as f64)),
                                ("canvas_tokens", JsonValue::Number(n.canvas_tokens as f64)),
                                ("recorded_at", JsonValue::Number(n.recorded_at.raw() as f64)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "edges",
                JsonValue::Array(
                    self.edges
                        .iter()
                        .map(|e| {
                            JsonValue::object(vec![
                                ("from", JsonValue::String(e.from.clone())),
                                ("to", JsonValue::String(e.to.clone())),
                                ("label", JsonValue::String(e.label.clone())),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("next_seq", JsonValue::Number(f64::from(self.next_seq))),
        ])
    }

    /// Restores a [`WorkingCanvas`] from JSON (used in Schema v13 / `.awbin` persistence).
    #[must_use]
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let session_id = v.field("session_id")?.as_str()?.to_string();
        let goal = v
            .field("goal")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let mut nodes = Vec::new();
        if let Some(arr) = v.field("nodes").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(id) = item.field("id").and_then(JsonValue::as_str) else {
                    continue;
                };
                nodes.push(CanvasNode {
                    id: id.to_string(),
                    kind: CanvasNodeKind::parse_str(
                        item.field("kind")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("observation"),
                    ),
                    status: CanvasStatus::parse_str(
                        item.field("status")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("active"),
                    ),
                    summary: item
                        .field("summary")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                    ccr_key: item
                        .field("ccr_key")
                        .and_then(JsonValue::as_str)
                        .map(ToString::to_string),
                    linked_node_id: item
                        .field("linked_node_id")
                        .and_then(JsonValue::as_u64)
                        .map(NodeId),
                    raw_tokens: item
                        .field("raw_tokens")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(4) as usize,
                    canvas_tokens: item
                        .field("canvas_tokens")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(4) as usize,
                    recorded_at: Timestamp::new(
                        item.field("recorded_at")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0),
                    ),
                });
            }
        }
        let mut edges = Vec::new();
        if let Some(arr) = v.field("edges").and_then(JsonValue::as_array) {
            for item in arr {
                if let (Some(from), Some(to)) = (
                    item.field("from").and_then(JsonValue::as_str),
                    item.field("to").and_then(JsonValue::as_str),
                ) {
                    edges.push(CanvasEdge {
                        from: from.to_string(),
                        to: to.to_string(),
                        label: item
                            .field("label")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("next")
                            .to_string(),
                    });
                }
            }
        }
        let next_seq = v
            .field("next_seq")
            .and_then(JsonValue::as_u64)
            .map_or((nodes.len() + 1) as u32, |n| n as u32);
        Some(Self {
            session_id,
            goal,
            nodes,
            edges,
            next_seq,
        })
    }
}

/// Abstraction layer inside the `TencentDB`-inspired 4-Layer Progressive Pyramid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PyramidLayer {
    /// `L3`: Persona, core blocks, preferences, and governing team context.
    L3PersonaCore,
    /// `L2`: Scenario synthesis (`WikiPage`, `Skill`, `Workflow`, `NodeSet` membership).
    L2Scenario,
    /// `L1`: Atomic claim / entity / fact node with bi-temporal belief metadata.
    L1Atom,
    /// `L0`: Grounded raw evidence (`RawSource`, `Episode`, or exact `CcrCache` payload).
    L0RawEvidence,
}

impl PyramidLayer {
    /// Canonical tier label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L3PersonaCore => "L3_persona_core",
            Self::L2Scenario => "L2_scenario",
            Self::L1Atom => "L1_atom",
            Self::L0RawEvidence => "L0_raw_evidence",
        }
    }
}

/// Single layer entry inside a [`PyramidDrillDown`] response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyramidLayerView {
    /// Layer level (`L3` -> `L2` -> `L1` -> `L0`).
    pub layer: PyramidLayer,
    /// Concise heading for this layer.
    pub title: String,
    /// Extracted grounded content at this resolution layer.
    pub content: String,
    /// Estimated token cost.
    pub tokens: usize,
    /// Provenance handles (node IDs, block labels, `NodeSet`s, or `ccr_<hex>` keys).
    pub refs: Vec<String>,
}

/// Complete 4-layer bidirectional drill-down trace (`L3 -> L2 -> L1 -> L0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyramidDrillDown {
    /// Anchor node from which the 4-layer pyramid was resolved.
    pub anchor_node_id: NodeId,
    /// Anchor node title.
    pub anchor_title: String,
    /// Ordered layers from `L3PersonaCore` down to `L0RawEvidence`.
    pub layers: Vec<PyramidLayerView>,
    /// Verbatim raw payload recovered from `CcrCache`, if referenced.
    pub raw_ccr_payload: Option<String>,
}

impl PyramidDrillDown {
    /// Renders the 4-layer pyramid as compact grounded Markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# 4-Layer Progressive Pyramid: {} ({})\n",
            self.anchor_title, self.anchor_node_id
        );
        for lv in &self.layers {
            let _ = writeln!(
                out,
                "## {} — {} (~{}t)",
                lv.layer.as_str(),
                lv.title,
                lv.tokens
            );
            if !lv.refs.is_empty() {
                let _ = writeln!(out, "_Refs: {}_", lv.refs.join(", "));
            }
            let _ = writeln!(out, "{}\n", lv.content);
        }
        out
    }

    /// Serializes this 4-layer drill-down to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            (
                "anchor_node_id",
                JsonValue::Number(self.anchor_node_id.raw() as f64),
            ),
            ("anchor_title", JsonValue::String(self.anchor_title.clone())),
            (
                "layers",
                JsonValue::Array(
                    self.layers
                        .iter()
                        .map(|lv| {
                            JsonValue::object(vec![
                                ("layer", JsonValue::String(lv.layer.as_str().to_string())),
                                ("title", JsonValue::String(lv.title.clone())),
                                ("content", JsonValue::String(lv.content.clone())),
                                ("tokens", JsonValue::Number(lv.tokens as f64)),
                                (
                                    "refs",
                                    JsonValue::Array(
                                        lv.refs
                                            .iter()
                                            .map(|r| JsonValue::String(r.clone()))
                                            .collect(),
                                    ),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "raw_ccr_payload",
                self.raw_ccr_payload
                    .as_ref()
                    .map_or(JsonValue::Null, |p| JsonValue::String(p.clone())),
            ),
        ])
    }
}

/// Evaluates whether `agent_id` may read `node` under combined per-node [`crate::model::AccessPolicy`],
/// enterprise [`TeamRegistry`] team membership, and Fixed Asset Bindings.
///
/// Strict [`AccessVisibility::Private`] nodes remain strictly owner-only unless explicitly tagged
/// with `extra_frontmatter["team_id"]` and `extra_frontmatter["team_visibility"] == "team"`.
#[must_use]
pub fn can_agent_read_node_rbac(
    store: &HypergraphStore,
    teams: &TeamRegistry,
    agent_id: Option<&str>,
    node: &Node,
) -> bool {
    if node.access.can_read(agent_id) {
        return true;
    }
    let Some(agent) = agent_id.map(|a| a.trim().to_ascii_lowercase()) else {
        return false;
    };
    if agent.is_empty() {
        return false;
    }

    // Strict private nodes stay owner-only unless explicitly opted into team visibility.
    if node.access.visibility == AccessVisibility::Private
        && node
            .extra_frontmatter
            .get("team_visibility")
            .is_none_or(|v| !v.eq_ignore_ascii_case("team"))
    {
        return false;
    }

    // 1. Explicit `team:<team_id>` in `allowed_agents` or `extra_frontmatter["team_id"]`.
    for allowed in &node.access.allowed_agents {
        if let Some(tid) = allowed.strip_prefix("team:")
            && teams.is_team_member(tid, &agent)
        {
            return true;
        }
    }
    if let Some(tid) = node.extra_frontmatter.get("team_id")
        && teams.is_team_member(tid, &agent)
    {
        return true;
    }

    // 2. Shared team NodeSets or explicit Fixed Asset Binding for this agent.
    let sets: BTreeSet<String> = node_sets_of(store, node.id)
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    for team in teams.teams_for_agent(&agent) {
        if sets.iter().any(|s| team.shared_node_sets.contains(s)) {
            return true;
        }
    }
    if let Some(binding) = teams.binding_for(&agent) {
        if binding.bound_skill_ids.contains(&node.id) {
            return true;
        }
        if sets.iter().any(|s| binding.bound_node_sets.contains(s)) {
            return true;
        }
        if let Some(ref scope) = node.project_scope
            && binding
                .bound_project_scopes
                .contains(&scope.to_ascii_lowercase())
        {
            return true;
        }
    }
    false
}

/// Resolves all active node IDs equipped to `agent_id` via Fixed Asset Bindings and team-shared `NodeSet`s.
#[must_use]
pub fn equipped_nodes_for_agent(
    store: &HypergraphStore,
    teams: &TeamRegistry,
    agent_id: &str,
) -> Vec<NodeId> {
    let mut allowed_sets = BTreeSet::new();
    let mut pinned_ids = BTreeSet::new();
    let mut allowed_scopes = BTreeSet::new();

    for team in teams.teams_for_agent(agent_id) {
        for ns in &team.shared_node_sets {
            allowed_sets.insert(ns.clone());
        }
    }
    if let Some(binding) = teams.binding_for(agent_id) {
        for ns in &binding.bound_node_sets {
            allowed_sets.insert(ns.clone());
        }
        for &sid in &binding.bound_skill_ids {
            pinned_ids.insert(sid);
        }
        for ps in &binding.bound_project_scopes {
            allowed_scopes.insert(ps.clone());
        }
    }

    let mut out = BTreeSet::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active || is_node_set_anchor(node) {
            continue;
        }
        if !can_agent_read_node_rbac(store, teams, Some(agent_id), node) {
            continue;
        }
        if pinned_ids.contains(&node.id) {
            out.insert(node.id);
            continue;
        }
        if let Some(ref ps) = node.project_scope
            && allowed_scopes.contains(&ps.to_ascii_lowercase())
        {
            out.insert(node.id);
            continue;
        }
        if !allowed_sets.is_empty() {
            let nsets = node_sets_of(store, node.id);
            if nsets
                .iter()
                .any(|s| allowed_sets.contains(&s.to_ascii_lowercase()))
            {
                out.insert(node.id);
            }
        }
    }
    out.into_iter().collect()
}

/// Builds a deterministic 4-layer progressive pyramid (`L3 Persona/Core -> L2 Scenario -> L1 Atom -> L0 Raw/CCR`)
/// anchored on `anchor_id`, enforcing [`TeamRegistry`] RBAC.
#[must_use]
pub fn drill_down_pyramid(
    store: &HypergraphStore,
    teams: &TeamRegistry,
    ccr: Option<&mut CcrCache>,
    anchor_id: NodeId,
    agent_id: Option<&str>,
    disk_dir: Option<&Path>,
) -> Option<PyramidDrillDown> {
    let anchor = store.node(anchor_id)?;
    if !can_agent_read_node_rbac(store, teams, agent_id, anchor) {
        return None;
    }

    // L3: Persona / Core Blocks / Team Governance context.
    let mut l3_lines = Vec::new();
    let mut l3_refs = Vec::new();
    for blk in store.core_blocks().values() {
        if blk.pinned && !blk.value.trim().is_empty() {
            l3_refs.push(format!("block:{}", blk.label));
            let snippet = truncate_one_line(&blk.value, 140);
            l3_lines.push(format!("- [block:{}] {snippet}", blk.label));
        }
    }
    if let Some(agent) = agent_id {
        for team in teams.teams_for_agent(agent) {
            let role = team
                .members
                .get(&agent.trim().to_ascii_lowercase())
                .map_or("member", |r| r.as_str());
            l3_refs.push(format!("team:{}", team.team_id));
            l3_lines.push(format!(
                "- [team:{}] {} (role={role}, shared_sets={})",
                team.team_id,
                team.name,
                team.shared_node_sets.len()
            ));
        }
    }
    for n in store.nodes() {
        if n.status == NodeStatus::Active
            && matches!(
                n.memory_category,
                Some(MemoryCategory::Profile | MemoryCategory::Preference)
            )
            && can_agent_read_node_rbac(store, teams, agent_id, n)
            && l3_lines.len() < 8
        {
            l3_refs.push(format!("{}", n.id));
            l3_lines.push(format!(
                "- [{}] {}",
                n.title,
                truncate_one_line(&n.content.digest, 110)
            ));
        }
    }
    let l3_body = if l3_lines.is_empty() {
        "No pinned persona/core blocks or team context.".to_string()
    } else {
        l3_lines.join("\n")
    };

    // L2: Scenario / NodeSets / Parent WikiPages & Skills.
    let mut l2_lines = Vec::new();
    let mut l2_refs = Vec::new();
    let sets = node_sets_of(store, anchor_id);
    if !sets.is_empty() {
        for s in &sets {
            l2_refs.push(format!("nodeset:{s}"));
        }
        l2_lines.push(format!("- NodeSets: {}", sets.join(", ")));
    }
    for &eid in store.incident_edges(anchor_id) {
        if let Some(edge) = store.edge(eid)
            && edge.temporal.valid_to.is_none()
        {
            for p in &edge.participants {
                if p.node != anchor_id
                    && let Some(nb) = store.node(p.node)
                    && nb.status == NodeStatus::Active
                    && !is_node_set_anchor(nb)
                    && matches!(
                        nb.kind,
                        NodeKind::WikiPage | NodeKind::Skill | NodeKind::Workflow
                    )
                    && can_agent_read_node_rbac(store, teams, agent_id, nb)
                {
                    l2_refs.push(format!("{}", nb.id));
                    l2_lines.push(format!(
                        "- [{} {}] {}: {}",
                        nb.kind.as_str(),
                        nb.id,
                        nb.title,
                        truncate_one_line(&nb.content.digest, 120)
                    ));
                }
            }
        }
    }
    if l2_lines.is_empty() {
        l2_refs.push(format!("{}", anchor.id));
        l2_lines.push(format!(
            "- [{} {}] {}",
            anchor.kind.as_str(),
            anchor.id,
            anchor.content.digest
        ));
    }
    let l2_body = l2_lines.join("\n");

    // L1: Atomic Node (belief, temporal validity, digest + claim metadata).
    let mut l1_body = format!(
        "Title: {} | Kind: {} | Tier: {} | Belief: {:.2}",
        anchor.title,
        anchor.kind.as_str(),
        anchor.memory_tier.as_str(),
        anchor.opinion.projected_probability()
    );
    if let Some(ref loc) = anchor.source_loc {
        let _ = write!(l1_body, " | Source: {loc}");
    }
    if let Some(ref ck) = anchor.claim_key {
        let _ = write!(l1_body, " | Claim: {}::{}", ck.subject, ck.predicate);
    }
    let _ = write!(l1_body, "\n{}", anchor.content.digest);

    // L0: Raw Evidence (`RawSource`/`Episode` neighbors + reversible `CcrCache` payload).
    let mut l0_lines = Vec::new();
    let mut l0_refs = Vec::new();
    let mut raw_ccr_payload = None;

    let ccr_candidate = anchor
        .extra_frontmatter
        .get("ccr_key")
        .cloned()
        .or_else(|| extract_inline_ccr_key(&anchor.content.full));
    if let Some(key) = ccr_candidate {
        l0_refs.push(key.clone());
        if let Some(cache) = ccr
            && let Some(recovered) = cache.retrieve(&key, None, None, disk_dir)
        {
            l0_lines.push(format!(
                "- [CCR {key}] recovered {} bytes verbatim",
                recovered.len()
            ));
            raw_ccr_payload = Some(recovered);
        }
    }

    for &eid in store.incident_edges(anchor_id) {
        if let Some(edge) = store.edge(eid)
            && edge.temporal.valid_to.is_none()
            && matches!(
                edge.kind,
                EdgeKind::Supports
                    | EdgeKind::Evidence
                    | EdgeKind::ContainsPassage
                    | EdgeKind::Demonstrates
            )
        {
            for p in &edge.participants {
                if p.node != anchor_id
                    && let Some(nb) = store.node(p.node)
                    && matches!(nb.kind, NodeKind::RawSource | NodeKind::Episode)
                    && can_agent_read_node_rbac(store, teams, agent_id, nb)
                {
                    l0_refs.push(format!("{}", nb.id));
                    l0_lines.push(format!(
                        "- [{} {} via {:?}] {}: {}",
                        nb.kind.as_str(),
                        nb.id,
                        edge.kind,
                        nb.title,
                        truncate_one_line(&nb.content.full, 180)
                    ));
                }
            }
        }
    }
    if l0_lines.is_empty() {
        l0_refs.push(format!("{}", anchor.id));
        l0_lines.push(anchor.content.full.clone());
    }
    let l0_body = l0_lines.join("\n");

    let layers = vec![
        PyramidLayerView {
            layer: PyramidLayer::L3PersonaCore,
            title: "Persona, Core Blocks & Team Scope".to_string(),
            tokens: estimate_tokens(&l3_body),
            content: l3_body,
            refs: l3_refs,
        },
        PyramidLayerView {
            layer: PyramidLayer::L2Scenario,
            title: "Scenario, NodeSets & Linked Synthesis".to_string(),
            tokens: estimate_tokens(&l2_body),
            content: l2_body,
            refs: l2_refs,
        },
        PyramidLayerView {
            layer: PyramidLayer::L1Atom,
            title: anchor.title.clone(),
            tokens: estimate_tokens(&l1_body),
            content: l1_body,
            refs: vec![format!("{}", anchor.id)],
        },
        PyramidLayerView {
            layer: PyramidLayer::L0RawEvidence,
            title: "Grounded Raw Evidence & CCR Drill-Down".to_string(),
            tokens: estimate_tokens(&l0_body),
            content: l0_body,
            refs: l0_refs,
        },
    ];

    Some(PyramidDrillDown {
        anchor_node_id: anchor.id,
        anchor_title: anchor.title.clone(),
        layers,
        raw_ccr_payload,
    })
}

fn default_edge_label(kind: CanvasNodeKind) -> &'static str {
    match kind {
        CanvasNodeKind::Goal => "start",
        CanvasNodeKind::ToolCall => "runs",
        CanvasNodeKind::Observation => "yields",
        CanvasNodeKind::Hypothesis => "proposes",
        CanvasNodeKind::Decision => "decides",
        CanvasNodeKind::Fix => "fixes",
        CanvasNodeKind::Failure => "fails",
    }
}

fn sanitize_mermaid_label(raw: &str, max_chars: usize) -> String {
    let single: String = raw
        .replace(['\n', '\r', '"', '`', '|'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if single.chars().count() <= max_chars {
        single
    } else {
        let mut s: String = single.chars().take(max_chars.saturating_sub(3)).collect();
        s.push_str("...");
        s
    }
}

fn truncate_one_line(raw: &str, max_chars: usize) -> String {
    sanitize_mermaid_label(raw, max_chars)
}

fn extract_inline_ccr_key(text: &str) -> Option<String> {
    let idx = text.find("ccr_")?;
    let rest = &text[idx..];
    let key: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if key.len() >= 12 { Some(key) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{add_to_node_sets, retain_node};
    use crate::model::{
        AccessPolicy, BiTemporal, NodeDraft, Opinion, Participant, ParticipantRole, SourceTrust,
        TeamRole,
    };

    #[test]
    fn working_canvas_compresses_logs_and_recovers_exact_raw_payload_via_drill_down() {
        let mut ccr = CcrCache::new();
        let mut canvas = WorkingCanvas::new(
            "sess-42",
            "Diagnose WAL checksum mismatch on crash recovery",
            Timestamp::new(100),
        );

        let mut noisy_log = String::new();
        for i in 0..80 {
            let _ = writeln!(noisy_log, "[INFO] replaying WAL frame #{i}: crc=ok");
        }
        noisy_log.push_str("[ERROR] torn write detected at frame #81 offset 4096\n");

        let step_id = canvas
            .record_step(
                &mut ccr,
                CanvasNodeKind::ToolCall,
                CanvasStatus::Failed,
                "forge test wal_recovery",
                Some(&noisy_log),
                Some("c1"),
                Some("runs"),
                None,
                Timestamp::new(110),
            )
            .id
            .clone();
        canvas.record_step(
            &mut ccr,
            CanvasNodeKind::Fix,
            CanvasStatus::Succeeded,
            "Skip partial tail frame when CRC mismatches",
            None,
            Some(&step_id),
            Some("fixes"),
            None,
            Timestamp::new(120),
        );

        let mermaid = canvas.render_mermaid();
        assert!(mermaid.contains("flowchart TD"));
        assert!(mermaid.contains("[ref:ccr_"));
        assert!(
            canvas.compression_ratio() > 0.60,
            "expected >60% compression, got {:.2}",
            canvas.compression_ratio()
        );

        let drill = canvas
            .drill_down(&mut ccr, None, &step_id, None, None, None)
            .expect("drill down succeeds");
        assert_eq!(drill.raw_payload.as_deref(), Some(noisy_log.as_str()));
    }

    #[test]
    fn four_layer_pyramid_and_team_rbac_work_end_to_end() {
        let mut store = HypergraphStore::new();
        let mut teams = TeamRegistry::new();
        let mut ccr = CcrCache::new();
        let now = Timestamp::new(500);

        teams
            .create_team("sre", "Site Reliability", "alice", now)
            .expect("create team");
        teams
            .add_member("sre", "alice", "bob", TeamRole::Member)
            .expect("add bob");
        teams
            .share_node_set("sre", "alice", "incidents")
            .expect("share incidents");

        let raw_text = "FULL RAW TRACE: timeout after 3000ms on shard-03";
        let compressed = ccr.compress(raw_text, &CompressConfig::default());

        let mut fact = NodeDraft::new(
            NodeKind::Fact,
            "Shard-03 Timeout Root Cause",
            "Shard-03 timed out after 3000ms due to lock contention.",
            now,
        );
        fact.source_trust = SourceTrust::HumanSpec;
        fact.access = AccessPolicy::shared("alice", ["team:sre"]);
        fact.extra_frontmatter
            .insert("ccr_key".to_string(), compressed.cache_key);
        let fid = retain_node(&mut store, fact).expect("retain").node_id;
        add_to_node_sets(&mut store, fid, &["incidents".to_string()], now).expect("set");

        let mut raw_draft = NodeDraft::new(NodeKind::RawSource, "Incident Log #3", raw_text, now);
        raw_draft.access = AccessPolicy::shared("alice", ["team:sre"]);
        let rid = retain_node(&mut store, raw_draft)
            .expect("retain raw")
            .node_id;
        let _ = store.add_hyperedge(
            EdgeKind::Supports,
            "supports",
            vec![
                Participant::new(rid, ParticipantRole::Subject),
                Participant::new(fid, ParticipantRole::Object),
            ],
            0.9,
            Opinion::from_source(SourceTrust::HumanSpec, 0.9),
            BiTemporal::new(now, now),
        );

        // Unauthorized outsider blocked; team member bob allowed.
        assert!(!can_agent_read_node_rbac(
            &store,
            &teams,
            Some("outsider"),
            store.node(fid).expect("fact")
        ));
        assert!(can_agent_read_node_rbac(
            &store,
            &teams,
            Some("bob"),
            store.node(fid).expect("fact")
        ));

        let pyramid = drill_down_pyramid(&store, &teams, Some(&mut ccr), fid, Some("bob"), None)
            .expect("bob can drill down 4-layer pyramid");
        assert_eq!(pyramid.layers.len(), 4);
        assert_eq!(pyramid.layers[0].layer, PyramidLayer::L3PersonaCore);
        assert_eq!(pyramid.layers[3].layer, PyramidLayer::L0RawEvidence);
        assert_eq!(pyramid.raw_ccr_payload.as_deref(), Some(raw_text));
        assert!(
            equipped_nodes_for_agent(&store, &teams, "bob").contains(&fid),
            "team-shared NodeSet should equip bob"
        );
    }
}
