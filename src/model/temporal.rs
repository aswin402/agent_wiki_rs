//! Bi-temporal intervals separating real-world validity from transaction time.

use crate::model::Timestamp;

/// Bi-temporal coordinates tracking both real-world validity (`valid_*`)
/// and knowledge-store assertion intervals (`tx_*`).
///
/// Half-open semantics: `[from, to)` where `to == None` means open-ended (`+inf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiTemporal {
    /// When the fact/relation began holding in the real world.
    pub valid_from: Timestamp,
    /// When the fact/relation ceased holding in the real world (`None` = still valid).
    pub valid_to: Option<Timestamp>,
    /// When the knowledge engine recorded this assertion.
    pub tx_from: Timestamp,
    /// When this assertion was retracted/superseded in transaction history (`None` = active).
    pub tx_to: Option<Timestamp>,
}

impl BiTemporal {
    /// Creates an open-ended bi-temporal interval starting at `valid_from` and recorded at `tx_from`.
    #[must_use]
    pub const fn new(valid_from: Timestamp, tx_from: Timestamp) -> Self {
        Self {
            valid_from,
            valid_to: None,
            tx_from,
            tx_to: None,
        }
    }

    /// Convenience constructor when valid time equals transaction time.
    #[must_use]
    pub const fn at(now: Timestamp) -> Self {
        Self::new(now, now)
    }

    /// Returns `true` if this interval holds at real-world time `valid_at`.
    #[must_use]
    pub const fn is_valid_at(&self, valid_at: Timestamp) -> bool {
        if valid_at.0 < self.valid_from.0 {
            return false;
        }
        match self.valid_to {
            Some(end) => valid_at.0 < end.0,
            None => true,
        }
    }

    /// Returns `true` if this assertion was active in the knowledge base at `known_at`.
    #[must_use]
    pub const fn is_known_at(&self, known_at: Timestamp) -> bool {
        if known_at.0 < self.tx_from.0 {
            return false;
        }
        match self.tx_to {
            Some(end) => known_at.0 < end.0,
            None => true,
        }
    }

    /// Evaluates whether this bi-temporal interval satisfies a [`TemporalQuery`].
    #[must_use]
    pub const fn matches(&self, query: TemporalQuery) -> bool {
        match query {
            TemporalQuery::Current(now) => self.is_valid_at(now) && self.tx_to.is_none(),
            TemporalQuery::PointInTime { valid_at, known_at } => {
                self.is_valid_at(valid_at) && self.is_known_at(known_at)
            }
            TemporalQuery::AllHistory => true,
        }
    }

    /// Returns `true` if the real-world validity intervals of `self` and `other` overlap.
    #[must_use]
    pub const fn valid_overlaps(&self, other: &Self) -> bool {
        let a_before_b = match self.valid_to {
            Some(a_end) => a_end.0 <= other.valid_from.0,
            None => false,
        };
        let b_before_a = match other.valid_to {
            Some(b_end) => b_end.0 <= self.valid_from.0,
            None => false,
        };
        !(a_before_b || b_before_a)
    }

    /// Closes the real-world validity interval at `end` (non-destructive belief update).
    pub fn close_valid(&mut self, end: Timestamp) {
        let clamped = Timestamp::new(end.0.max(self.valid_from.0));
        self.valid_to = Some(clamped);
    }

    /// Closes the transaction interval at `end` (retroactive belief retraction/revision).
    pub fn close_tx(&mut self, end: Timestamp) {
        let clamped = Timestamp::new(end.0.max(self.tx_from.0));
        self.tx_to = Some(clamped);
    }

    /// Computes the exact canonical **Allen Interval Algebra** relation between `self`'s
    /// real-world validity interval `[a_start, a_end)` and `other`'s `[b_start, b_end)`
    /// (treating open-ended `valid_to == None` as `+inf = u64::MAX`).
    #[must_use]
    pub const fn allen_relation(&self, other: &Self) -> AllenRelation {
        let a_s = self.valid_from.0;
        let a_e = match self.valid_to {
            Some(t) => t.0,
            None => u64::MAX,
        };
        let b_s = other.valid_from.0;
        let b_e = match other.valid_to {
            Some(t) => t.0,
            None => u64::MAX,
        };
        allen_relation_endpoints(a_s, a_e, b_s, b_e)
    }

    /// Returns `true` if `self`'s valid-time relation to `other` is in `allowed`.
    #[must_use]
    pub fn satisfies_allen(&self, other: &Self, allowed: &[AllenRelation]) -> bool {
        let rel = self.allen_relation(other);
        allowed.contains(&rel)
    }
}

/// All 13 mutually exclusive, jointly exhaustive **Allen Interval Algebra** relations
/// between two intervals `A = [a_s, a_e)` and `B = [b_s, b_e)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AllenRelation {
    /// `A` ends strictly before `B` starts (`a_e < b_s`).
    Before,
    /// `A` starts strictly after `B` ends (`a_s > b_e`).
    After,
    /// `A` ends at the exact instant `B` starts (`a_e == b_s`, `a_s < a_e`).
    Meets,
    /// `A` starts at the exact instant `B` ends (`a_s == b_e`, `b_s < b_e`).
    MetBy,
    /// `A` starts before `B`, ends strictly inside `B` (`a_s < b_s < a_e < b_e`).
    Overlaps,
    /// `B` overlaps `A` (`b_s < a_s < b_e < a_e`).
    OverlappedBy,
    /// `A` and `B` start together; `A` ends earlier (`a_s == b_s && a_e < b_e`).
    Starts,
    /// `A` and `B` start together; `A` ends later (`a_s == b_s && a_e > b_e`).
    StartedBy,
    /// `A` is strictly contained inside `B` (`b_s < a_s && a_e < b_e`).
    During,
    /// `A` strictly contains `B` (`a_s < b_s && b_e < a_e`).
    Contains,
    /// `A` starts later and finishes at the same instant as `B` (`b_s < a_s && a_e == b_e`).
    Finishes,
    /// `A` starts earlier and finishes at the same instant as `B` (`a_s < b_s && a_e == b_e`).
    FinishedBy,
    /// `A` and `B` share identical start and end endpoints (`a_s == b_s && a_e == b_e`).
    Equals,
}

impl AllenRelation {
    /// Canonical lowercase label for CLI, MCP, and JSON serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Before => "before",
            Self::After => "after",
            Self::Meets => "meets",
            Self::MetBy => "met_by",
            Self::Overlaps => "overlaps",
            Self::OverlappedBy => "overlapped_by",
            Self::Starts => "starts",
            Self::StartedBy => "started_by",
            Self::During => "during",
            Self::Contains => "contains",
            Self::Finishes => "finishes",
            Self::FinishedBy => "finished_by",
            Self::Equals => "equals",
        }
    }

    /// Parses a relation name (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "before" | "<" => Some(Self::Before),
            "after" | ">" => Some(Self::After),
            "meets" | "m" => Some(Self::Meets),
            "met_by" | "metby" | "mi" => Some(Self::MetBy),
            "overlaps" | "o" => Some(Self::Overlaps),
            "overlapped_by" | "overlappedby" | "oi" => Some(Self::OverlappedBy),
            "starts" | "s" => Some(Self::Starts),
            "started_by" | "startedby" | "si" => Some(Self::StartedBy),
            "during" | "d" => Some(Self::During),
            "contains" | "di" => Some(Self::Contains),
            "finishes" | "f" => Some(Self::Finishes),
            "finished_by" | "finishedby" | "fi" => Some(Self::FinishedBy),
            "equals" | "=" | "eq" => Some(Self::Equals),
            _ => None,
        }
    }

    /// Exact algebraic converse relation (`rel(A, B).inverse() == rel(B, A)`).
    #[must_use]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Before => Self::After,
            Self::After => Self::Before,
            Self::Meets => Self::MetBy,
            Self::MetBy => Self::Meets,
            Self::Overlaps => Self::OverlappedBy,
            Self::OverlappedBy => Self::Overlaps,
            Self::Starts => Self::StartedBy,
            Self::StartedBy => Self::Starts,
            Self::During => Self::Contains,
            Self::Contains => Self::During,
            Self::Finishes => Self::FinishedBy,
            Self::FinishedBy => Self::Finishes,
            Self::Equals => Self::Equals,
        }
    }

    /// Returns `true` when the two intervals share at least one interior point in time.
    #[must_use]
    pub const fn is_concurrent(self) -> bool {
        !matches!(self, Self::Before | Self::After | Self::Meets | Self::MetBy)
    }
}

/// Pure arithmetic classification of all 13 Allen Interval Algebra relations over `[a_s, a_e)` and `[b_s, b_e)`.
#[must_use]
pub const fn allen_relation_endpoints(a_s: u64, a_e: u64, b_s: u64, b_e: u64) -> AllenRelation {
    if a_s == b_s && a_e == b_e {
        return AllenRelation::Equals;
    }
    if a_e < b_s {
        return AllenRelation::Before;
    }
    if a_s > b_e {
        return AllenRelation::After;
    }
    if a_e == b_s && a_s < b_s {
        return AllenRelation::Meets;
    }
    if a_s == b_e && b_s < a_s {
        return AllenRelation::MetBy;
    }
    if a_s == b_s {
        return if a_e < b_e {
            AllenRelation::Starts
        } else {
            AllenRelation::StartedBy
        };
    }
    if a_e == b_e {
        return if a_s > b_s {
            AllenRelation::Finishes
        } else {
            AllenRelation::FinishedBy
        };
    }
    if a_s < b_s {
        if a_e < b_e {
            AllenRelation::Overlaps
        } else {
            AllenRelation::Contains
        }
    } else if a_e < b_e {
        AllenRelation::During
    } else {
        AllenRelation::OverlappedBy
    }
}

/// Temporal lens used when querying the knowledge hypergraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalQuery {
    /// Only facts currently valid at `now` and not retracted.
    Current(Timestamp),
    /// Point-in-time historical query: what was valid at `valid_at` as known at `known_at`.
    PointInTime {
        /// Real-world target timestamp.
        valid_at: Timestamp,
        /// Knowledge-state cutoff timestamp.
        known_at: Timestamp,
    },
    /// Include all historical and superseded records (for audit or diffing).
    AllHistory,
}

impl TemporalQuery {
    /// Returns the effective evaluation timestamp for recency/decay math.
    #[must_use]
    pub const fn reference_time(self) -> Timestamp {
        match self {
            Self::Current(now) => now,
            Self::PointInTime { valid_at, .. } => valid_at,
            Self::AllHistory => Timestamp(u64::MAX / 2),
        }
    }
}
