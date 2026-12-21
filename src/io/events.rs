//! Reactive **`MemoryEventBus`** & Local NDJSON / HTTP Webhook Dispatcher
//! (`mem0ai/mem0` webhooks-inspired, 100% pure-`std` safe Rust, 0 external crates).
//!
//! Emits structured lifecycle events (`MemoryAdded`, `MemoryUpdated`, `MemoryDeleted`,
//! `MemoryNoop`, `ConflictDetected`, `BranchForked`, `BranchMerged`, `SkillCertified`,
//! `SkillRevoked`, `CoAccessPromoted`) into a bounded in-memory ring buffer, optional
//! append-only `.agent_wiki/events.jsonl` sink, and optional local HTTP/1.1 webhook URLs.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::Result;
use crate::io::http::post_json;
use crate::io::json::JsonValue;
use crate::model::{NodeId, Timestamp};

const MAX_EVENT_RING: usize = 512;

/// Typed lifecycle event emitted by `agent_wiki_rs` mutations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryEventKind {
    /// A new memory node was added.
    MemoryAdded,
    /// An existing memory was evolved/updated.
    MemoryUpdated,
    /// A memory was soft-deleted / contracted.
    MemoryDeleted,
    /// An idempotent upsert produced no mutation.
    MemoryNoop,
    /// An epistemic contradiction or immutable block occurred.
    ConflictDetected,
    /// A copy-on-write memory branch was forked.
    BranchForked,
    /// A memory branch was 3-way merged into another branch.
    BranchMerged,
    /// A skill was certified via `Signet`.
    SkillCertified,
    /// A skill was revoked via `Signet` kill-switch.
    SkillRevoked,
    /// Recurring co-accessed pairs were promoted to `CoAccessed` edges.
    CoAccessPromoted,
}

impl MemoryEventKind {
    /// Canonical `snake_case` event type label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MemoryAdded => "memory_added",
            Self::MemoryUpdated => "memory_updated",
            Self::MemoryDeleted => "memory_deleted",
            Self::MemoryNoop => "memory_noop",
            Self::ConflictDetected => "conflict_detected",
            Self::BranchForked => "branch_forked",
            Self::BranchMerged => "branch_merged",
            Self::SkillCertified => "skill_certified",
            Self::SkillRevoked => "skill_revoked",
            Self::CoAccessPromoted => "co_access_promoted",
        }
    }

    /// Parses a `snake_case` event type string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "memory_added" => Some(Self::MemoryAdded),
            "memory_updated" => Some(Self::MemoryUpdated),
            "memory_deleted" => Some(Self::MemoryDeleted),
            "memory_noop" => Some(Self::MemoryNoop),
            "conflict_detected" => Some(Self::ConflictDetected),
            "branch_forked" => Some(Self::BranchForked),
            "branch_merged" => Some(Self::BranchMerged),
            "skill_certified" => Some(Self::SkillCertified),
            "skill_revoked" => Some(Self::SkillRevoked),
            "co_access_promoted" => Some(Self::CoAccessPromoted),
            _ => None,
        }
    }
}

/// Structured event payload emitted onto [`MemoryEventBus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEvent {
    /// Monotonic event sequence number.
    pub seq: u64,
    /// Event kind.
    pub kind: MemoryEventKind,
    /// Logical timestamp.
    pub timestamp: Timestamp,
    /// Active branch where event occurred.
    pub branch: String,
    /// Optional primary node ID affected.
    pub node_id: Option<NodeId>,
    /// Concise human-readable summary.
    pub summary: String,
}

impl MemoryEvent {
    /// Serializes this event to canonical [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("seq", JsonValue::Number(self.seq as f64)),
            ("kind", JsonValue::String(self.kind.as_str().to_string())),
            ("timestamp", JsonValue::Number(self.timestamp.raw() as f64)),
            ("branch", JsonValue::String(self.branch.clone())),
            (
                "node_id",
                self.node_id
                    .map_or(JsonValue::Null, |id| JsonValue::String(id.to_string())),
            ),
            ("summary", JsonValue::String(self.summary.clone())),
        ])
    }
}

/// Webhook endpoint subscription filtering specific [`MemoryEventKind`]s (empty = all events).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebhookSubscription {
    /// Local HTTP webhook URL (e.g. `"http://127.0.0.1:9001/hooks/wiki"`).
    pub url: String,
    /// Event kinds subscribed to (empty = wildcard all events).
    pub kinds: Vec<MemoryEventKind>,
}

/// Reactive event bus with bounded ring buffer, NDJSON file sink, and optional HTTP webhook delivery.
#[derive(Debug, Clone, Default)]
pub struct MemoryEventBus {
    next_seq: u64,
    events: Vec<MemoryEvent>,
    /// Optional append-only NDJSON log file path (e.g. `.agent_wiki/events.jsonl`).
    pub jsonl_sink: Option<PathBuf>,
    /// Optional local HTTP webhook subscribers.
    pub webhooks: Vec<WebhookSubscription>,
}

impl MemoryEventBus {
    /// Creates an empty event bus.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures an append-only NDJSON sink file for emitted events.
    pub fn set_jsonl_sink(&mut self, path: impl Into<PathBuf>) {
        self.jsonl_sink = Some(path.into());
    }

    /// Registers a local HTTP webhook subscriber.
    pub fn subscribe_webhook(&mut self, url: impl Into<String>, kinds: Vec<MemoryEventKind>) {
        let u = url.into();
        if !u.trim().is_empty() && !self.webhooks.iter().any(|w| w.url == u) {
            self.webhooks.push(WebhookSubscription { url: u, kinds });
        }
    }

    /// Emits a [`MemoryEvent`], persisting to `jsonl_sink` (if configured) and dispatching to matching webhooks.
    pub fn emit(
        &mut self,
        kind: MemoryEventKind,
        branch: impl Into<String>,
        node_id: Option<NodeId>,
        summary: impl Into<String>,
        timestamp: Timestamp,
    ) -> MemoryEvent {
        self.next_seq = self.next_seq.saturating_add(1);
        let ev = MemoryEvent {
            seq: self.next_seq,
            kind,
            timestamp,
            branch: branch.into(),
            node_id,
            summary: summary.into(),
        };
        self.events.push(ev.clone());
        if self.events.len() > MAX_EVENT_RING {
            let excess = self.events.len() - MAX_EVENT_RING;
            self.events.drain(0..excess);
        }
        if let Some(ref sink) = self.jsonl_sink {
            let _ = append_event_jsonl(sink, &ev);
        }
        for sub in &self.webhooks {
            if sub.kinds.is_empty() || sub.kinds.contains(&kind) {
                let body = ev.to_json().to_json_string();
                let _ = post_json(&sub.url, &body, None, Duration::from_millis(500));
            }
        }
        ev
    }

    /// Returns the most recent `limit` emitted events (newest last).
    #[must_use]
    pub fn recent(&self, limit: usize) -> &[MemoryEvent] {
        let start = self.events.len().saturating_sub(limit);
        &self.events[start..]
    }

    /// Total events emitted over this bus's lifetime.
    #[must_use]
    pub const fn total_emitted(&self) -> u64 {
        self.next_seq
    }
}

/// Appends one [`MemoryEvent`] line to an NDJSON file.
pub fn append_event_jsonl(path: &Path, ev: &MemoryEvent) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", ev.to_json().to_json_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_bus_records_ring_and_writes_ndjson_sink() {
        let dir = std::env::temp_dir().join(format!("agent_wiki_events_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let sink = dir.join("events.jsonl");

        let mut bus = MemoryEventBus::new();
        bus.set_jsonl_sink(&sink);
        let ev1 = bus.emit(
            MemoryEventKind::MemoryAdded,
            "main",
            Some(NodeId(1)),
            "added n1",
            Timestamp(10),
        );
        let ev2 = bus.emit(
            MemoryEventKind::BranchForked,
            "exp",
            None,
            "forked exp",
            Timestamp(20),
        );
        assert_eq!(ev1.seq, 1);
        assert_eq!(ev2.seq, 2);
        assert_eq!(bus.recent(10).len(), 2);
        let disk = fs::read_to_string(&sink).expect("read sink");
        assert!(disk.contains("memory_added"));
        assert!(disk.contains("branch_forked"));
        let _ = fs::remove_dir_all(&dir);
    }
}
