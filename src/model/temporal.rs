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
