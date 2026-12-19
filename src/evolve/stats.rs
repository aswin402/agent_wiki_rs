//! Paired A/B Statistical Evaluation Engine (`SkillOpt` `evalkit`-inspired, pure `std` Rust).
//!
//! Provides publication-grade statistical validation for skill optimization, candidate promotion,
//! and regression gating without any external dependencies:
//! - **Exact Two-Sided & One-Sided `McNemar`'s Test** via log-space binomial tail summation on
//!   discordant pairs (`b` = A failed & B passed, `c` = A passed & B failed) plus Edwards
//!   continuity-corrected chi-squared statistic.
//! - **Deterministic Paired Percentile Bootstrap Confidence Interval** (seeded `SplitMix64`)
//!   over per-case paired score deltas `(B - A)`.
//! - **Optional Zero-Regression Invariant** (`strict_no_regression`: requires $c = 0$).

use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;

/// Single paired evaluation observation comparing baseline condition `A` vs candidate condition `B`
/// on the exact same task case.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedObservation {
    /// Stable task/case identifier.
    pub case_id: String,
    /// Continuous score of baseline condition `A` in `[0.0, 1.0]`.
    pub score_a: f64,
    /// Continuous score of candidate condition `B` in `[0.0, 1.0]`.
    pub score_b: f64,
    /// Binary pass/fail outcome under baseline condition `A`.
    pub pass_a: bool,
    /// Binary pass/fail outcome under candidate condition `B`.
    pub pass_b: bool,
}

impl PairedObservation {
    /// Creates a paired observation deriving binary pass flags from `threshold` (typically `0.5`).
    #[must_use]
    pub fn from_scores(
        case_id: impl Into<String>,
        score_a: f64,
        score_b: f64,
        threshold: f64,
    ) -> Self {
        Self {
            case_id: case_id.into(),
            score_a,
            score_b,
            pass_a: score_a >= threshold,
            pass_b: score_b >= threshold,
        }
    }

    /// Creates a purely binary pass/fail paired observation (`1.0` = pass, `0.0` = fail).
    #[must_use]
    pub fn from_binary(case_id: impl Into<String>, pass_a: bool, pass_b: bool) -> Self {
        Self {
            case_id: case_id.into(),
            score_a: if pass_a { 1.0 } else { 0.0 },
            score_b: if pass_b { 1.0 } else { 0.0 },
            pass_a,
            pass_b,
        }
    }
}

/// Configuration for [`evaluate_paired_ab`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbEvalConfig {
    /// Significance threshold $\alpha$ (default `0.05`).
    pub alpha: f64,
    /// Number of deterministic paired bootstrap resamples (default `2000`).
    pub bootstrap_resamples: usize,
    /// Deterministic PRNG seed for bootstrap resampling (default `0x5EED_A8E7_0005`).
    pub seed: u64,
    /// Minimum mean score improvement (`mean(B - A)`) required to pass the gate.
    pub min_delta: f64,
    /// When `true`, any binary regression (`pass_a && !pass_b`) rejects the candidate.
    pub strict_no_regression: bool,
    /// When `true`, requires statistical significance (`ci_low > 0` or one-sided `McNemar` `p < alpha`).
    pub require_significance: bool,
}

impl Default for AbEvalConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            bootstrap_resamples: 2_000,
            seed: 0x5EED_A8E7_0005,
            min_delta: 0.0,
            strict_no_regression: true,
            require_significance: false,
        }
    }
}

/// Exact paired `McNemar`'s contingency table and binomial p-values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNemarResult {
    /// Total paired tasks evaluated.
    pub n_total: usize,
    /// Both A and B passed ($n_{11}$).
    pub both_pass: usize,
    /// A failed, B passed ($b = n_{01}$, improvements).
    pub a_fail_b_pass: usize,
    /// A passed, B failed ($c = n_{10}$, regressions).
    pub a_pass_b_fail: usize,
    /// Both A and B failed ($n_{00}$).
    pub both_fail: usize,
    /// Edwards continuity-corrected $\chi^2 = (\max(0, |b - c| - 1))^2 / (b + c)$.
    pub chi2_corrected: f64,
    /// Exact two-sided binomial $p$-value on discordant pairs $(b, c)$.
    pub exact_two_sided_p: f64,
    /// Exact one-sided p-value testing `P(B wins) > 0.5`.
    pub exact_one_sided_p: f64,
}

/// Deterministic paired percentile bootstrap confidence interval for `E[B - A]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapCi {
    /// Observed sample mean delta `mean(B - A)`.
    pub mean_delta: f64,
    /// Lower confidence bound (e.g. 2.5th percentile at $\alpha = 0.05$).
    pub ci_low: f64,
    /// Upper confidence bound (e.g. 97.5th percentile at $\alpha = 0.05$).
    pub ci_high: f64,
    /// Number of resamples used.
    pub resamples: usize,
    /// Nominal confidence level (`1.0 - alpha`).
    pub confidence_level: f64,
}

/// Complete paired A/B statistical evaluation report.
#[derive(Debug, Clone, PartialEq)]
pub struct AbEvalReport {
    /// Exact `McNemar`'s test results on binary pass/fail pairs.
    pub mcnemar: McNemarResult,
    /// Paired percentile bootstrap confidence interval on continuous score deltas.
    pub bootstrap: BootstrapCi,
    /// Baseline condition `A` pass rate.
    pub pass_rate_a: f64,
    /// Candidate condition `B` pass rate.
    pub pass_rate_b: f64,
    /// Baseline condition `A` mean continuous score.
    pub mean_score_a: f64,
    /// Candidate condition `B` mean continuous score.
    pub mean_score_b: f64,
    /// Case IDs that improved (`!pass_a && pass_b`).
    pub improved_cases: Vec<String>,
    /// Case IDs that regressed (`pass_a && !pass_b`).
    pub regressed_cases: Vec<String>,
    /// Whether improvement is statistically significant at configured $\alpha$.
    pub statistically_significant: bool,
    /// Overall promotion gate verdict under [`AbEvalConfig`].
    pub gate_passed: bool,
    /// Concise human-readable reason for the verdict.
    pub verdict_reason: String,
}

impl AbEvalReport {
    /// Renders a concise publication-ready Markdown summary table.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Paired A/B Statistical Evaluation (`evalkit`)\n");
        let _ = writeln!(
            out,
            "- **Gate Verdict:** {} ({})",
            if self.gate_passed { "PASS" } else { "REJECT" },
            self.verdict_reason
        );
        let _ = writeln!(
            out,
            "- **Tasks Evaluated:** {} | **Pass Rate:** {:.1}% -> {:.1}% | **Mean Score:** {:.4} -> {:.4} (delta {:+.4})",
            self.mcnemar.n_total,
            self.pass_rate_a * 100.0,
            self.pass_rate_b * 100.0,
            self.mean_score_a,
            self.mean_score_b,
            self.bootstrap.mean_delta,
        );
        let _ = writeln!(
            out,
            "- **McNemar Discordant Pairs:** improved `b={}`, regressed `c={}` (both_pass={}, both_fail={}) | exact two-sided `p={:.5}`, one-sided `p={:.5}`, `chi2={:.3}`",
            self.mcnemar.a_fail_b_pass,
            self.mcnemar.a_pass_b_fail,
            self.mcnemar.both_pass,
            self.mcnemar.both_fail,
            self.mcnemar.exact_two_sided_p,
            self.mcnemar.exact_one_sided_p,
            self.mcnemar.chi2_corrected,
        );
        let _ = writeln!(
            out,
            "- **Paired Bootstrap {:.0}% CI ({} resamples):** `[{:+.4}, {:+.4}]` | **Statistically Significant:** {}",
            self.bootstrap.confidence_level * 100.0,
            self.bootstrap.resamples,
            self.bootstrap.ci_low,
            self.bootstrap.ci_high,
            self.statistically_significant,
        );
        if !self.regressed_cases.is_empty() {
            let _ = writeln!(
                out,
                "- **Regressed Cases:** {}",
                self.regressed_cases.join(", ")
            );
        }
        if !self.improved_cases.is_empty() {
            let _ = writeln!(
                out,
                "- **Improved Cases:** {}",
                self.improved_cases.join(", ")
            );
        }
        out
    }
}

/// Evaluates paired observations `(A, B)` using exact `McNemar`'s test and deterministic paired bootstrap CI.
#[must_use]
pub fn evaluate_paired_ab(observations: &[PairedObservation], cfg: AbEvalConfig) -> AbEvalReport {
    let n = observations.len();
    if n == 0 {
        return AbEvalReport {
            mcnemar: McNemarResult {
                n_total: 0,
                both_pass: 0,
                a_fail_b_pass: 0,
                a_pass_b_fail: 0,
                both_fail: 0,
                chi2_corrected: 0.0,
                exact_two_sided_p: 1.0,
                exact_one_sided_p: 1.0,
            },
            bootstrap: BootstrapCi {
                mean_delta: 0.0,
                ci_low: 0.0,
                ci_high: 0.0,
                resamples: 0,
                confidence_level: (1.0 - cfg.alpha).clamp(0.5, 0.999),
            },
            pass_rate_a: 0.0,
            pass_rate_b: 0.0,
            mean_score_a: 0.0,
            mean_score_b: 0.0,
            improved_cases: Vec::new(),
            regressed_cases: Vec::new(),
            statistically_significant: false,
            gate_passed: false,
            verdict_reason: "empty evaluation manifest".to_string(),
        };
    }

    let mut both_pass = 0_usize;
    let mut b = 0_usize;
    let mut c = 0_usize;
    let mut both_fail = 0_usize;
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    let mut deltas = Vec::with_capacity(n);
    let mut improved_cases = Vec::new();
    let mut regressed_cases = Vec::new();

    for obs in observations {
        match (obs.pass_a, obs.pass_b) {
            (true, true) => both_pass += 1,
            (false, true) => {
                b += 1;
                improved_cases.push(obs.case_id.clone());
            }
            (true, false) => {
                c += 1;
                regressed_cases.push(obs.case_id.clone());
            }
            (false, false) => both_fail += 1,
        }
        sum_a += obs.score_a;
        sum_b += obs.score_b;
        deltas.push(obs.score_b - obs.score_a);
    }

    let mcnemar = exact_mcnemar(n, both_pass, b, c, both_fail);
    let bootstrap = paired_bootstrap_ci(&deltas, cfg.bootstrap_resamples, cfg.alpha, cfg.seed);

    let n_f = n as f64;
    let pass_rate_a = (both_pass + c) as f64 / n_f;
    let pass_rate_b = (both_pass + b) as f64 / n_f;
    let mean_score_a = sum_a / n_f;
    let mean_score_b = sum_b / n_f;

    let alpha = cfg.alpha.clamp(1e-6, 0.5);
    let significant_mcnemar = b > c && mcnemar.exact_one_sided_p < alpha;
    let significant_bootstrap = bootstrap.mean_delta > 0.0 && bootstrap.ci_low > 0.0;
    let statistically_significant = significant_mcnemar || significant_bootstrap;

    let mut reasons = Vec::new();
    if cfg.strict_no_regression && c > 0 {
        reasons.push(format!(
            "{c} binary regression(s) violated no-regression gate"
        ));
    }
    if bootstrap.mean_delta < cfg.min_delta - 1e-9 {
        reasons.push(format!(
            "mean delta {:+.4} < min_delta {:+.4}",
            bootstrap.mean_delta, cfg.min_delta
        ));
    }
    if cfg.require_significance && !statistically_significant {
        reasons.push(format!(
            "not significant at alpha={alpha:.3} (one-sided McNemar p={:.4}, bootstrap CI=[{:+.4}, {:+.4}])",
            mcnemar.exact_one_sided_p, bootstrap.ci_low, bootstrap.ci_high
        ));
    }

    let gate_passed = reasons.is_empty();
    let verdict_reason = if gate_passed {
        if statistically_significant {
            format!(
                "significant gain {:+.4} (b={b}, c={c}, p={:.4}, CI=[{:+.4}, {:+.4}])",
                bootstrap.mean_delta,
                mcnemar.exact_one_sided_p,
                bootstrap.ci_low,
                bootstrap.ci_high
            )
        } else {
            format!(
                "non-regressing delta {:+.4} (b={b}, c={c})",
                bootstrap.mean_delta
            )
        }
    } else {
        reasons.join("; ")
    };

    AbEvalReport {
        mcnemar,
        bootstrap,
        pass_rate_a,
        pass_rate_b,
        mean_score_a,
        mean_score_b,
        improved_cases,
        regressed_cases,
        statistically_significant,
        gate_passed,
        verdict_reason,
    }
}

/// Computes exact `McNemar`'s test (log-space binomial tails + Edwards continuity-corrected chi-squared).
#[must_use]
pub fn exact_mcnemar(
    n_total: usize,
    both_pass: usize,
    a_fail_b_pass: usize,
    a_pass_b_fail: usize,
    both_fail: usize,
) -> McNemarResult {
    let m = a_fail_b_pass + a_pass_b_fail;
    if m == 0 {
        return McNemarResult {
            n_total,
            both_pass,
            a_fail_b_pass,
            a_pass_b_fail,
            both_fail,
            chi2_corrected: 0.0,
            exact_two_sided_p: 1.0,
            exact_one_sided_p: 1.0,
        };
    }

    let diff = a_fail_b_pass.abs_diff(a_pass_b_fail) as f64;
    let adj = (diff - 1.0).max(0.0);
    let chi2_corrected = (adj * adj) / m as f64;

    let min_bc = a_fail_b_pass.min(a_pass_b_fail);
    let lower_tail = binomial_cdf_half(m, min_bc);
    let exact_two_sided_p = (2.0 * lower_tail).min(1.0);

    // One-sided P(Bin(m, 0.5) >= b) = P(Bin(m, 0.5) <= m - b) = P(Bin(m, 0.5) <= c)
    let exact_one_sided_p = binomial_cdf_half(m, a_pass_b_fail).min(1.0);

    McNemarResult {
        n_total,
        both_pass,
        a_fail_b_pass,
        a_pass_b_fail,
        both_fail,
        chi2_corrected,
        exact_two_sided_p,
        exact_one_sided_p,
    }
}

/// Exact cumulative binomial probability $P(\text{Bin}(m, 0.5) \le k)$ computed in log-space.
fn binomial_cdf_half(m: usize, k: usize) -> f64 {
    if k >= m {
        return 1.0;
    }
    let mut ln_fact = vec![0.0_f64; m + 1];
    for i in 1..=m {
        ln_fact[i] = ln_fact[i - 1] + (i as f64).ln();
    }
    let log2_m = (m as f64) * std::f64::consts::LN_2;
    let mut sum = 0.0_f64;
    for i in 0..=k {
        let log_pmf = ln_fact[m] - ln_fact[i] - ln_fact[m - i] - log2_m;
        sum += log_pmf.exp();
    }
    sum.clamp(0.0, 1.0)
}

/// Computes a deterministic paired percentile bootstrap confidence interval over `deltas`.
#[must_use]
pub fn paired_bootstrap_ci(deltas: &[f64], resamples: usize, alpha: f64, seed: u64) -> BootstrapCi {
    let n = deltas.len();
    let conf = (1.0 - alpha.clamp(1e-6, 0.5)).clamp(0.5, 0.9999);
    if n == 0 {
        return BootstrapCi {
            mean_delta: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            resamples: 0,
            confidence_level: conf,
        };
    }
    let mean_delta = deltas.iter().sum::<f64>() / n as f64;
    let reps = resamples.max(100);
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    let mut boot_means = Vec::with_capacity(reps);
    let inv_n = 1.0 / n as f64;

    for _ in 0..reps {
        let mut acc = 0.0_f64;
        for _ in 0..n {
            state = splitmix64(state);
            let idx = (state as usize) % n;
            acc += deltas[idx];
        }
        boot_means.push(acc * inv_n);
    }
    boot_means.sort_by(f64::total_cmp);

    let lo_idx = (((alpha / 2.0) * (reps as f64 - 1.0)).floor() as usize).min(reps - 1);
    let hi_idx = (((1.0 - alpha / 2.0) * (reps as f64 - 1.0)).ceil() as usize).min(reps - 1);

    BootstrapCi {
        mean_delta,
        ci_low: boot_means[lo_idx],
        ci_high: boot_means[hi_idx],
        resamples: reps,
        confidence_level: conf,
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Parses a JSON paired A/B evaluation manifest (`[{"id":"...", "score_a":0.0, "score_b":1.0, ...}]`
/// or `{"observations": [...]}`).
pub fn parse_paired_observations_json(raw: &str) -> Result<Vec<PairedObservation>> {
    let parsed = JsonValue::parse(raw)?;
    let arr = match &parsed {
        JsonValue::Array(items) => items.as_slice(),
        JsonValue::Object(_) => parsed
            .field("observations")
            .or_else(|| parsed.field("cases"))
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                WikiError::Parse(
                    "paired A/B JSON must be an array or an object with 'observations'".to_string(),
                )
            })?,
        _ => {
            return Err(WikiError::Parse(
                "paired A/B JSON must be an array or object".to_string(),
            ));
        }
    };

    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let case_id = item
            .field("case_id")
            .or_else(|| item.field("id"))
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("case_{}", idx + 1), ToString::to_string);
        let pass_a = item.field("pass_a").and_then(JsonValue::as_bool);
        let pass_b = item.field("pass_b").and_then(JsonValue::as_bool);
        let score_a = item
            .field("score_a")
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| if pass_a.unwrap_or(false) { 1.0 } else { 0.0 });
        let score_b = item
            .field("score_b")
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| if pass_b.unwrap_or(false) { 1.0 } else { 0.0 });
        out.push(PairedObservation {
            case_id,
            score_a,
            score_b,
            pass_a: pass_a.unwrap_or(score_a >= 0.5),
            pass_b: pass_b.unwrap_or(score_b >= 0.5),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_mcnemar_matches_known_binomial_values() {
        // 8 improvements, 0 regressions -> two-sided exact p = 2 * (0.5)^8 = 2/256 = 0.0078125
        let res = exact_mcnemar(20, 10, 8, 0, 2);
        assert!((res.exact_two_sided_p - 0.007_812_5).abs() < 1e-9);
        assert!((res.exact_one_sided_p - 0.003_906_25).abs() < 1e-9);
        assert!((res.chi2_corrected - (49.0 / 8.0)).abs() < 1e-9);
    }

    #[test]
    fn bootstrap_and_gate_block_noisy_regression() {
        let noisy = vec![
            PairedObservation::from_binary("t1", false, true),
            PairedObservation::from_binary("t2", true, false),
            PairedObservation::from_binary("t3", true, true),
            PairedObservation::from_binary("t4", false, false),
        ];
        let rep = evaluate_paired_ab(
            &noisy,
            AbEvalConfig {
                strict_no_regression: true,
                require_significance: true,
                ..AbEvalConfig::default()
            },
        );
        assert!(!rep.gate_passed);
        assert!(!rep.statistically_significant);
        assert_eq!(rep.mcnemar.a_pass_b_fail, 1);

        let clear_win: Vec<PairedObservation> = (0..10)
            .map(|i| PairedObservation::from_scores(format!("c{i}"), 0.2, 0.9, 0.5))
            .collect();
        let win_rep = evaluate_paired_ab(
            &clear_win,
            AbEvalConfig {
                strict_no_regression: true,
                require_significance: true,
                ..AbEvalConfig::default()
            },
        );
        assert!(win_rep.gate_passed);
        assert!(win_rep.statistically_significant);
        assert!(win_rep.bootstrap.ci_low > 0.5);
    }
}
