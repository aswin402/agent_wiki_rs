//! Subjective Logic opinion calculus for epistemic uncertainty and source trust.
//!
//! Implements Jøsang's Subjective Logic: opinions `(b, d, u, a)` where
//! `b + d + u = 1`, trust discounting (`⊗`), cumulative belief fusion (`⊕`),
//! and epistemic conflict measurement for AGM belief revision.

/// Prior weight `W = 2` for canonical Beta-to-Subjective-Logic mapping.
const PRIOR_WEIGHT: f64 = 2.0;

/// Trust tier of an information source, mapped to a Subjective Logic trust opinion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceTrust {
    /// Empirically verified by automated tests, compiler, or execution proof.
    VerifiedTest,
    /// Explicitly authored by human in `AGENTS.md`, `CLAUDE.md`, or spec.
    HumanSpec,
    /// Synthesized and linted wiki page or curated documentation.
    CuratedWiki,
    /// Directly observed by an agent via tool output.
    AgentObserved,
    /// Inferred or hypothesized by an agent without direct verification.
    AgentInferred,
    /// Unverified rumor, stale log, or noisy heuristic extraction.
    Unverified,
}

impl SourceTrust {
    /// Converts a source trust tier into its Subjective Logic trust opinion.
    #[must_use]
    pub const fn trust_opinion(self) -> Opinion {
        match self {
            Self::VerifiedTest => Opinion::new_unchecked(0.96, 0.01, 0.03, 0.5),
            Self::HumanSpec => Opinion::new_unchecked(0.92, 0.02, 0.06, 0.5),
            Self::CuratedWiki => Opinion::new_unchecked(0.82, 0.03, 0.15, 0.5),
            Self::AgentObserved => Opinion::new_unchecked(0.72, 0.05, 0.23, 0.5),
            Self::AgentInferred => Opinion::new_unchecked(0.45, 0.10, 0.45, 0.5),
            Self::Unverified => Opinion::new_unchecked(0.20, 0.15, 0.65, 0.5),
        }
    }

    /// Numeric authority rank used as tie-breaker in AGM belief revision.
    #[must_use]
    pub const fn authority_rank(self) -> u8 {
        match self {
            Self::VerifiedTest => 5,
            Self::HumanSpec => 4,
            Self::CuratedWiki => 3,
            Self::AgentObserved => 2,
            Self::AgentInferred => 1,
            Self::Unverified => 0,
        }
    }

    /// Canonical string identifier for serialization and display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedTest => "verified_test",
            Self::HumanSpec => "human_spec",
            Self::CuratedWiki => "curated_wiki",
            Self::AgentObserved => "agent_observed",
            Self::AgentInferred => "agent_inferred",
            Self::Unverified => "unverified",
        }
    }
}

/// A Subjective Logic binomial opinion `ω = (b, d, u, a)` with `b + d + u = 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opinion {
    /// Belief mass supporting the proposition.
    pub belief: f64,
    /// Disbelief mass refuting the proposition.
    pub disbelief: f64,
    /// Epistemic uncertainty mass (vacuity / lack of evidence).
    pub uncertainty: f64,
    /// Prior base rate used when projecting uncertainty into probability.
    pub base_rate: f64,
}

impl Opinion {
    /// Internal const constructor when invariants are statically verified.
    #[must_use]
    pub const fn new_unchecked(
        belief: f64,
        disbelief: f64,
        uncertainty: f64,
        base_rate: f64,
    ) -> Self {
        Self {
            belief,
            disbelief,
            uncertainty,
            base_rate,
        }
    }

    /// Constructs a normalized Subjective Logic opinion from non-negative masses.
    #[must_use]
    pub fn new(belief: f64, disbelief: f64, uncertainty: f64, base_rate: f64) -> Self {
        let b = belief.max(0.0);
        let d = disbelief.max(0.0);
        let u = uncertainty.max(0.0);
        let sum = b + d + u;
        let a = base_rate.clamp(0.0, 1.0);
        if sum <= f64::EPSILON {
            Self {
                belief: 0.0,
                disbelief: 0.0,
                uncertainty: 1.0,
                base_rate: a,
            }
        } else {
            Self {
                belief: b / sum,
                disbelief: d / sum,
                uncertainty: u / sum,
                base_rate: a,
            }
        }
    }

    /// Creates a vacuous (total ignorance) opinion with given base rate.
    #[must_use]
    pub const fn vacuous(base_rate: f64) -> Self {
        Self {
            belief: 0.0,
            disbelief: 0.0,
            uncertainty: 1.0,
            base_rate,
        }
    }

    /// Maps positive evidence `pos` and negative evidence `neg` into an opinion.
    #[must_use]
    pub fn from_evidence(pos: f64, neg: f64, base_rate: f64) -> Self {
        let r = pos.max(0.0);
        let s = neg.max(0.0);
        let denom = r + s + PRIOR_WEIGHT;
        Self::new(r / denom, s / denom, PRIOR_WEIGHT / denom, base_rate)
    }

    /// Creates a claim opinion discounted by its [`SourceTrust`] tier.
    #[must_use]
    pub fn from_source(trust: SourceTrust, claim_confidence: f64) -> Self {
        let c = claim_confidence.clamp(0.05, 0.99);
        let raw_claim = Self::new(c, 0.0, 1.0 - c, 0.5);
        trust.trust_opinion().trust_discount(raw_claim)
    }

    /// Projected probability `P(ω) = b + a * u`.
    #[must_use]
    pub fn projected_probability(&self) -> f64 {
        (self.belief + self.base_rate * self.uncertainty).clamp(0.0, 1.0)
    }

    /// Epistemic dominance score combining committed belief, certainty, and projection.
    ///
    /// Strictly prefers well-evidenced claims (`low u, high b`) over vacuous claims
    /// even if both have similar projected probabilities.
    #[must_use]
    pub fn epistemic_strength(&self) -> f64 {
        let certainty = 1.0 - self.uncertainty;
        0.55 * self.belief
            + 0.30 * self.projected_probability() * certainty
            + 0.15 * self.projected_probability()
            - 0.45 * self.disbelief
    }

    /// Trust discounting operator `ω_A^X = ω_A^B ⊗ ω_B^X`.
    ///
    /// Scales the target opinion's belief and disbelief by `self.belief`,
    /// transferring remaining mass into epistemic uncertainty.
    #[must_use]
    pub fn trust_discount(self, target: Self) -> Self {
        let b = self.belief * target.belief;
        let d = self.belief * target.disbelief;
        let u = self.disbelief + self.uncertainty + self.belief * target.uncertainty;
        Self::new(b, d, u, target.base_rate)
    }

    /// Cumulative belief fusion `ω_1 ⊕ ω_2` for independent corroborating evidence.
    #[must_use]
    pub fn cumulative_fuse(self, other: Self) -> Self {
        let kappa = self.uncertainty + other.uncertainty - self.uncertainty * other.uncertainty;
        if kappa <= 1e-12 {
            // Dogmatic limit: equal-weight average
            let b = f64::midpoint(self.belief, other.belief);
            let d = f64::midpoint(self.disbelief, other.disbelief);
            let a = f64::midpoint(self.base_rate, other.base_rate);
            Self::new(b, d, 0.0, a)
        } else {
            let b = (self.belief * other.uncertainty + other.belief * self.uncertainty) / kappa;
            let d =
                (self.disbelief * other.uncertainty + other.disbelief * self.uncertainty) / kappa;
            let u = (self.uncertainty * other.uncertainty) / kappa;
            let a = if (self.uncertainty + other.uncertainty
                - 2.0 * self.uncertainty * other.uncertainty)
                .abs()
                > 1e-12
            {
                (self.base_rate * other.uncertainty + other.base_rate * self.uncertainty
                    - (self.base_rate + other.base_rate) * self.uncertainty * other.uncertainty)
                    / (self.uncertainty + other.uncertainty
                        - 2.0 * self.uncertainty * other.uncertainty)
            } else {
                f64::midpoint(self.base_rate, other.base_rate)
            };
            Self::new(b, d, u, a)
        }
    }

    /// Returns a weakened opinion with additional disbelief/uncertainty when contradicted.
    #[must_use]
    pub fn penalize_contradiction(self, opponent: Self) -> Self {
        let added_disbelief = 0.35 * opponent.belief;
        let b = (self.belief - 0.25 * opponent.belief).max(0.0);
        let d = (self.disbelief + added_disbelief).min(0.95);
        let u = (1.0 - b - d).max(0.05);
        Self::new(b, d, u, self.base_rate)
    }

    /// Measures degree of conflict between two competing opinions asserting mutually exclusive values.
    #[must_use]
    pub fn opposition_conflict(self, other: Self) -> f64 {
        // High when both opposing assertions have strong belief and low uncertainty.
        let both_certain = (1.0 - self.uncertainty) * (1.0 - other.uncertainty);
        let mutual_belief = self.belief * other.belief;
        (0.5 * both_certain + 0.5 * mutual_belief).clamp(0.0, 1.0)
    }
}

impl Default for Opinion {
    fn default() -> Self {
        Self::from_source(SourceTrust::AgentObserved, 0.80)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trust_discount_preserves_simplex() {
        let trust = SourceTrust::HumanSpec.trust_opinion();
        let claim = Opinion::from_evidence(8.0, 1.0, 0.5);
        let discounted = trust.trust_discount(claim);
        let sum = discounted.belief + discounted.disbelief + discounted.uncertainty;
        assert!((sum - 1.0).abs() < 1e-9, "simplex violated: {sum}");
        assert!(discounted.uncertainty >= claim.uncertainty);
    }

    #[test]
    fn cumulative_fusion_reduces_uncertainty() {
        let a = Opinion::from_source(SourceTrust::AgentObserved, 0.8);
        let b = Opinion::from_source(SourceTrust::AgentObserved, 0.8);
        let fused = a.cumulative_fuse(b);
        assert!(
            fused.uncertainty < a.uncertainty,
            "fusion should reduce uncertainty"
        );
        assert!(
            fused.belief > a.belief,
            "corroborating fusion should raise belief"
        );
    }

    #[test]
    fn verified_test_dominates_unverified_claim() {
        let verified = Opinion::from_source(SourceTrust::VerifiedTest, 0.95);
        let rumor = Opinion::from_source(SourceTrust::Unverified, 0.95);
        assert!(
            verified.epistemic_strength() > rumor.epistemic_strength() + 0.4,
            "verified={:.3} vs rumor={:.3}",
            verified.epistemic_strength(),
            rumor.epistemic_strength()
        );
    }
}
