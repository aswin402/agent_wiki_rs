//! Pure-`std` Stratified **Semi-Naive Recursive `Datalog` Reasoning Engine** with Verifiable
//! Derivation Proof Trees (`semantica-agi/semantica`-inspired, zero external crates).
//!
//! Automatically projects active [`HypergraphStore`] facts, typed edges, `NodeSet` memberships,
//! tags, and [`crate::model::OntologySchema`] `is_a` hierarchies into an Extensional Database
//! (`EDB`), evaluates declarative Horn-clause rules (supporting recursion & stratified negation
//! `!pred(...)`) to a guaranteed finite fixpoint, and emits exact derivation proof trees showing
//! *which rule and which grounded premises* deduced every derived fact!
//!
//! # Rule Syntax
//! ```text
//! reaches(X, Y) :- code_calls(X, Y).
//! reaches(X, Z) :- reaches(X, Y), code_calls(Y, Z).
//! risky_entry(X) :- reaches(X, Y), has_tag(Y, "unsafe"), !has_tag(X, "audited").
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::graph::{HypergraphStore, node_sets_of};
use crate::model::{NodeStatus, Timestamp};

/// Grounded Datalog atom `(predicate, args)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DatalogFact {
    /// Lowercase predicate name (e.g., `"code_calls"`, `"reaches"`, `"has_tag"`).
    pub predicate: String,
    /// Ordered ground constant arguments (e.g., `["n1", "n2"]`).
    pub args: Vec<String>,
}

impl DatalogFact {
    /// Creates a new grounded fact.
    #[must_use]
    pub fn new(predicate: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            predicate: predicate.into().to_ascii_lowercase(),
            args,
        }
    }

    /// Formats as canonical `pred("a", "b")`.
    #[must_use]
    pub fn display(&self) -> String {
        format!("{}({})", self.predicate, self.args.join(", "))
    }
}

/// Term inside a Datalog rule atom: variable (uppercase/underscore) or ground constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatalogTerm {
    /// Logic variable bound during unification (e.g., `X`, `Y`, `Target`).
    Var(String),
    /// Ground constant string (e.g., `"unsafe"`, `"n4"`, `"skill"`).
    Const(String),
    /// Wildcard `_` matching any ground value without binding.
    Wildcard,
}

/// Rule head/body atom (`predicate(t1, t2, ...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatalogAtom {
    /// Lowercase predicate name.
    pub predicate: String,
    /// Terms in argument order.
    pub terms: Vec<DatalogTerm>,
}

/// Body literal in a Horn clause (positive or stratified negated `!atom`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatalogLiteral {
    /// `true` for negated literal (`!pred(...)` or `not pred(...)`).
    pub negated: bool,
    /// Underlying predicate atom.
    pub atom: DatalogAtom,
}

/// Declarative Horn clause rule `head :- body_1, body_2, ...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatalogRule {
    /// Human-readable rule label (`r1`, `r2`, ...).
    pub name: String,
    /// Derived head atom.
    pub head: DatalogAtom,
    /// Conjunction of body literals.
    pub body: Vec<DatalogLiteral>,
}

/// Single step in a verifiable derivation proof tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivationStep {
    /// Derived ground fact.
    pub fact: DatalogFact,
    /// Rule name that deduced this fact (`"EDB"` for base hypergraph facts).
    pub rule_name: String,
    /// Exact grounded body premises that fired `rule_name`.
    pub premises: Vec<DatalogFact>,
}

/// Complete output of evaluating a Datalog program over [`HypergraphStore`].
#[derive(Debug, Clone)]
pub struct DatalogEvalReport {
    /// Total base EDB facts projected from the hypergraph + custom inputs.
    pub edb_fact_count: usize,
    /// Newly derived IDB facts (excluding base EDB facts).
    pub derived_facts: Vec<DatalogFact>,
    /// All known facts (EDB + IDB) indexed by predicate name.
    pub facts_by_pred: BTreeMap<String, BTreeSet<Vec<String>>>,
    /// Verifiable derivation provenance for every derived fact.
    pub derivations: BTreeMap<DatalogFact, DerivationStep>,
    /// Number of semi-naive fixpoint iterations executed across strata.
    pub iterations: usize,
    /// `true` if `max_derived` cap was hit before full fixpoint.
    pub truncated: bool,
}

impl DatalogEvalReport {
    /// Queries all derived or base facts matching `predicate`.
    #[must_use]
    pub fn query_predicate(&self, predicate: &str) -> Vec<DatalogFact> {
        let key = predicate.to_ascii_lowercase();
        self.facts_by_pred.get(&key).map_or_default(|set| {
            set.iter()
                .map(|args| DatalogFact::new(key.clone(), args.clone()))
                .collect()
        })
    }

    /// Renders a human-readable recursive proof tree explaining how `fact` was derived.
    #[must_use]
    pub fn explain_fact(&self, fact: &DatalogFact, max_depth: usize) -> String {
        let mut out = String::new();
        let mut visited = BTreeSet::new();
        self.write_proof(fact, 0, max_depth, &mut visited, &mut out);
        out
    }

    fn write_proof(
        &self,
        fact: &DatalogFact,
        indent: usize,
        max_depth: usize,
        visited: &mut BTreeSet<DatalogFact>,
        out: &mut String,
    ) {
        let pad = "  ".repeat(indent);
        if let Some(step) = self.derivations.get(fact) {
            let _ = writeln!(out, "{pad}- {}  [via {}]", fact.display(), step.rule_name);
            if indent < max_depth && visited.insert(fact.clone()) {
                for prem in &step.premises {
                    self.write_proof(prem, indent + 1, max_depth, visited, out);
                }
            }
        } else {
            let exists = self
                .facts_by_pred
                .get(&fact.predicate)
                .is_some_and(|s| s.contains(&fact.args));
            if exists {
                let _ = writeln!(out, "{pad}- {}  [EDB base fact]", fact.display());
            } else {
                let _ = writeln!(out, "{pad}- {}  [NOT DERIVED]", fact.display());
            }
        }
    }
}

/// Parses declarative Datalog Horn-clause rules separated by `.` (ignoring `#` / `%` / `//` comments).
pub fn parse_datalog_rules(program: &str) -> Result<Vec<DatalogRule>> {
    // Strip line comments cleanly.
    let mut cleaned = String::with_capacity(program.len());
    for line in program.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with('%')
            || trimmed.starts_with("//")
        {
            continue;
        }
        cleaned.push_str(trimmed);
        cleaned.push(' ');
    }

    let mut rules = Vec::new();
    for (idx, raw_stmt) in cleaned.split('.').enumerate() {
        let stmt = raw_stmt.trim();
        if stmt.is_empty() {
            continue;
        }
        let (head_str, body_str) = stmt.split_once(":-").ok_or_else(|| {
            WikiError::InvalidInput(format!("Datalog rule missing `:-`: `{stmt}`"))
        })?;
        let head = parse_atom(head_str.trim())?;
        let body_parts = split_top_level_commas(body_str.trim());
        if body_parts.is_empty() {
            return Err(WikiError::InvalidInput(format!(
                "Datalog rule has empty body: `{stmt}`"
            )));
        }
        let mut body = Vec::with_capacity(body_parts.len());
        for part in body_parts {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let (negated, atom_str) = if let Some(rest) = p.strip_prefix('!') {
                (true, rest.trim())
            } else if let Some(rest) = p.strip_prefix("not ") {
                (true, rest.trim())
            } else {
                (false, p)
            };
            body.push(DatalogLiteral {
                negated,
                atom: parse_atom(atom_str)?,
            });
        }
        rules.push(DatalogRule {
            name: format!("rule_{}", idx + 1),
            head,
            body,
        });
    }
    Ok(rules)
}

fn parse_atom(raw: &str) -> Result<DatalogAtom> {
    let open = raw
        .find('(')
        .ok_or_else(|| WikiError::InvalidInput(format!("Datalog atom missing `(`: `{raw}`")))?;
    let close = raw
        .rfind(')')
        .ok_or_else(|| WikiError::InvalidInput(format!("Datalog atom missing `)`: `{raw}`")))?;
    if close <= open {
        return Err(WikiError::InvalidInput(format!(
            "Malformed Datalog atom: `{raw}`"
        )));
    }
    let predicate = raw[..open].trim().to_ascii_lowercase();
    if predicate.is_empty() {
        return Err(WikiError::InvalidInput(format!(
            "Empty predicate in Datalog atom: `{raw}`"
        )));
    }
    let inner = &raw[open + 1..close];
    let mut terms = Vec::new();
    for part in split_top_level_commas(inner) {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        if t == "_" {
            terms.push(DatalogTerm::Wildcard);
        } else if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
            || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
        {
            terms.push(DatalogTerm::Const(t[1..t.len() - 1].to_string()));
        } else if t
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase() || c == '?')
        {
            terms.push(DatalogTerm::Var(t.trim_start_matches('?').to_string()));
        } else {
            terms.push(DatalogTerm::Const(t.to_string()));
        }
    }
    Ok(DatalogAtom { predicate, terms })
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0_usize;
    let mut in_quotes = false;
    let mut quote_ch = '"';
    let mut start = 0_usize;
    for (idx, ch) in s.char_indices() {
        if in_quotes {
            if ch == quote_ch {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quotes = true;
                quote_ch = ch;
            }
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Projects active hypergraph nodes, typed edges, tags, `NodeSet`s, and `OntologySchema` `is_a`
/// edges into a base Datalog Extensional Database (`EDB`).
#[must_use]
pub fn project_store_to_edb(
    store: &HypergraphStore,
    now: Timestamp,
) -> BTreeMap<String, BTreeSet<Vec<String>>> {
    let mut db: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();
    let mut insert = |pred: &str, args: Vec<String>| {
        db.entry(pred.to_ascii_lowercase())
            .or_default()
            .insert(args);
    };

    for node in store.nodes() {
        if node.status != NodeStatus::Active || !node.temporal.is_valid_at(now) {
            continue;
        }
        let nid = node.id.to_string();
        insert("node", vec![nid.clone()]);
        insert(
            "node_kind",
            vec![nid.clone(), node.kind.as_str().to_string()],
        );
        insert("node_title", vec![nid.clone(), node.title.clone()]);
        if let Some(ref ps) = node.project_scope {
            insert("in_project", vec![nid.clone(), ps.clone()]);
        }
        for tag in &node.tags {
            insert("has_tag", vec![nid.clone(), tag.to_ascii_lowercase()]);
        }
        for set_name in node_sets_of(store, node.id) {
            insert("in_set", vec![nid.clone(), set_name]);
        }
        if let Some(ref ck) = node.claim_key {
            insert(
                "claim",
                vec![
                    ck.subject.to_ascii_lowercase(),
                    ck.predicate.to_ascii_lowercase(),
                    ck.value.to_ascii_lowercase(),
                ],
            );
        }
    }

    for edge in store.edges() {
        if !edge.temporal.is_valid_at(now) || edge.temporal.tx_to.is_some() {
            continue;
        }
        if edge.participants.len() >= 2 {
            let src = edge.participants[0].node.to_string();
            let pred_kind = edge.kind.as_str();
            let clean_label = edge
                .label
                .trim()
                .to_ascii_lowercase()
                .replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_");
            for dst_p in edge.participants.iter().skip(1) {
                let dst = dst_p.node.to_string();
                insert(pred_kind, vec![src.clone(), dst.clone()]);
                insert(
                    "edge",
                    vec![src.clone(), pred_kind.to_string(), dst.clone()],
                );
                if !clean_label.is_empty() {
                    insert(&clean_label, vec![src.clone(), dst]);
                }
            }
        }
    }

    // Project declared `OntologySchema` `is_a` taxonomy edges!
    for (child, ty) in &store.ontology().types {
        if let Some(ref parent) = ty.parent {
            insert(
                "is_a",
                vec![child.to_ascii_lowercase(), parent.to_ascii_lowercase()],
            );
        }
    }

    db
}

/// Evaluates declarative stratified Datalog `rules` over [`HypergraphStore`] (plus optional
/// `extra_facts`) using **semi-naive fixpoint evaluation** with explicit derivation proof trees.
pub fn evaluate_datalog(
    store: &HypergraphStore,
    rules: &[DatalogRule],
    extra_facts: &[DatalogFact],
    now: Timestamp,
    max_derived: usize,
) -> Result<DatalogEvalReport> {
    let mut db = project_store_to_edb(store, now);
    for f in extra_facts {
        db.entry(f.predicate.clone())
            .or_default()
            .insert(f.args.clone());
    }
    let edb_fact_count: usize = db.values().map(BTreeSet::len).sum();
    let max_cap = max_derived.max(1);

    // Stratify rules cleanly: rules without negated literals in stratum 0, rules referencing
    // negated predicates after the strata defining those predicates (reject negative cycles!).
    let strata = stratify_rules(rules)?;

    let mut derived_facts: Vec<DatalogFact> = Vec::new();
    let mut derivations: BTreeMap<DatalogFact, DerivationStep> = BTreeMap::new();
    let mut total_iterations = 0_usize;
    let mut truncated = false;

    for stratum_rules in strata {
        // Semi-naive delta tables for predicates modified within this stratum.
        let mut delta: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();
        let mut first_round = true;

        loop {
            if derived_facts.len() >= max_cap {
                truncated = true;
                break;
            }
            total_iterations += 1;
            let mut next_delta: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();

            for rule in &stratum_rules {
                // Separate positive literals from negated literals (evaluate positive first for ground bindings!).
                let pos_lits: Vec<&DatalogAtom> = rule
                    .body
                    .iter()
                    .filter(|l| !l.negated)
                    .map(|l| &l.atom)
                    .collect();
                let neg_lits: Vec<&DatalogAtom> = rule
                    .body
                    .iter()
                    .filter(|l| l.negated)
                    .map(|l| &l.atom)
                    .collect();

                if pos_lits.is_empty() {
                    continue;
                }

                // Semi-naive optimization: after round 1, require at least one positive literal
                // to match a freshly derived fact from `delta`!
                let active_positions: Vec<Option<usize>> = if first_round {
                    vec![None]
                } else {
                    let mut idxs = Vec::new();
                    for (pos_i, lit) in pos_lits.iter().enumerate() {
                        if delta.get(&lit.predicate).is_some_and(|s| !s.is_empty()) {
                            idxs.push(Some(pos_i));
                        }
                    }
                    idxs
                };

                for delta_slot in active_positions {
                    let mut env = BTreeMap::new();
                    let mut premises = Vec::new();
                    let mut out_bindings = Vec::new();
                    solve_positive_conjunction(
                        &pos_lits,
                        0,
                        delta_slot,
                        &db,
                        &delta,
                        &mut env,
                        &mut premises,
                        &mut out_bindings,
                    );

                    for (bound_env, prem_facts) in out_bindings {
                        // Enforce all stratified negated literals!
                        let neg_ok = neg_lits.iter().all(|nlit| {
                            instantiate_atom(nlit, &bound_env).is_none_or(|nf| {
                                !db.get(&nf.predicate)
                                    .is_some_and(|set| set.contains(&nf.args))
                            })
                        });
                        if !neg_ok {
                            continue;
                        }
                        if let Some(head_fact) = instantiate_atom(&rule.head, &bound_env) {
                            let already = db
                                .get(&head_fact.predicate)
                                .is_some_and(|s| s.contains(&head_fact.args))
                                || next_delta
                                    .get(&head_fact.predicate)
                                    .is_some_and(|s| s.contains(&head_fact.args));
                            if !already {
                                next_delta
                                    .entry(head_fact.predicate.clone())
                                    .or_default()
                                    .insert(head_fact.args.clone());
                                derivations.insert(
                                    head_fact.clone(),
                                    DerivationStep {
                                        fact: head_fact.clone(),
                                        rule_name: rule.name.clone(),
                                        premises: prem_facts,
                                    },
                                );
                                derived_facts.push(head_fact);
                                if derived_facts.len() >= max_cap {
                                    truncated = true;
                                    break;
                                }
                            }
                        }
                    }
                    if truncated {
                        break;
                    }
                }
                if truncated {
                    break;
                }
            }

            first_round = false;
            if next_delta.is_empty() {
                break;
            }
            for (pred, tuples) in &next_delta {
                db.entry(pred.clone())
                    .or_default()
                    .extend(tuples.iter().cloned());
            }
            delta = next_delta;
        }
        if truncated {
            break;
        }
    }

    Ok(DatalogEvalReport {
        edb_fact_count,
        derived_facts,
        facts_by_pred: db,
        derivations,
        iterations: total_iterations,
        truncated,
    })
}

fn stratify_rules(rules: &[DatalogRule]) -> Result<Vec<Vec<DatalogRule>>> {
    let mut stratum: BTreeMap<String, usize> = BTreeMap::new();
    for r in rules {
        stratum.entry(r.head.predicate.clone()).or_insert(0);
        for lit in &r.body {
            stratum.entry(lit.atom.predicate.clone()).or_insert(0);
        }
    }
    let max_strata = rules.len().max(1);
    for _ in 0..=max_strata {
        let mut changed = false;
        for r in rules {
            let mut h_s = stratum.get(&r.head.predicate).copied().unwrap_or(0);
            for lit in &r.body {
                let b_s = stratum.get(&lit.atom.predicate).copied().unwrap_or(0);
                let req = if lit.negated { b_s + 1 } else { b_s };
                if req > h_s {
                    h_s = req;
                    changed = true;
                }
            }
            if h_s > max_strata {
                return Err(WikiError::InvalidInput(format!(
                    "unstratifiable negative recursion detected involving predicate `{}`",
                    r.head.predicate
                )));
            }
            stratum.insert(r.head.predicate.clone(), h_s);
        }
        if !changed {
            break;
        }
    }
    let mut grouped: BTreeMap<usize, Vec<DatalogRule>> = BTreeMap::new();
    for r in rules {
        let s = stratum.get(&r.head.predicate).copied().unwrap_or(0);
        grouped.entry(s).or_default().push(r.clone());
    }
    Ok(grouped.into_values().collect())
}

#[allow(clippy::too_many_arguments)]
fn solve_positive_conjunction(
    lits: &[&DatalogAtom],
    idx: usize,
    delta_slot: Option<usize>,
    db: &BTreeMap<String, BTreeSet<Vec<String>>>,
    delta: &BTreeMap<String, BTreeSet<Vec<String>>>,
    env: &mut BTreeMap<String, String>,
    premises: &mut Vec<DatalogFact>,
    out: &mut Vec<(BTreeMap<String, String>, Vec<DatalogFact>)>,
) {
    if idx == lits.len() {
        out.push((env.clone(), premises.clone()));
        return;
    }
    let atom = lits[idx];
    let source = if delta_slot == Some(idx) { delta } else { db };
    let Some(candidates) = source.get(&atom.predicate) else {
        return;
    };
    for tuple in candidates {
        if tuple.len() != atom.terms.len() {
            continue;
        }
        let mut newly_bound = Vec::new();
        let mut matched = true;
        for (term, val) in atom.terms.iter().zip(tuple.iter()) {
            match term {
                DatalogTerm::Wildcard => {}
                DatalogTerm::Const(c) => {
                    if c != val {
                        matched = false;
                        break;
                    }
                }
                DatalogTerm::Var(v) => {
                    if let Some(existing) = env.get(v) {
                        if existing != val {
                            matched = false;
                            break;
                        }
                    } else {
                        env.insert(v.clone(), val.clone());
                        newly_bound.push(v.clone());
                    }
                }
            }
        }
        if matched {
            premises.push(DatalogFact::new(atom.predicate.clone(), tuple.clone()));
            solve_positive_conjunction(lits, idx + 1, delta_slot, db, delta, env, premises, out);
            premises.pop();
        }
        for k in newly_bound {
            env.remove(&k);
        }
    }
}

fn instantiate_atom(atom: &DatalogAtom, env: &BTreeMap<String, String>) -> Option<DatalogFact> {
    let mut args = Vec::with_capacity(atom.terms.len());
    for term in &atom.terms {
        match term {
            DatalogTerm::Const(c) => args.push(c.clone()),
            DatalogTerm::Var(v) => args.push(env.get(v)?.clone()),
            DatalogTerm::Wildcard => return None,
        }
    }
    Some(DatalogFact::new(atom.predicate.clone(), args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::retain_node;
    use crate::model::{
        BiTemporal, EdgeKind, NodeDraft, NodeKind, Opinion, Participant, ParticipantRole,
    };

    #[test]
    fn semi_naive_recursive_datalog_derives_transitive_reachability_negation_and_proof_tree() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(1_000);
        let a = retain_node(
            &mut store,
            NodeDraft::new(NodeKind::Entity, "api_entry", "entry", now),
        )
        .expect("a")
        .node_id;
        let b = retain_node(
            &mut store,
            NodeDraft::new(NodeKind::Entity, "auth_mid", "mid", now),
        )
        .expect("b")
        .node_id;
        let mut c_draft = NodeDraft::new(NodeKind::Entity, "raw_sql", "sql", now);
        c_draft.tags.push("unsafe".to_string());
        let c = retain_node(&mut store, c_draft).expect("c").node_id;

        for (u, v) in [(a, b), (b, c), (c, a)] {
            // Deliberate cycle a -> b -> c -> a proves semi-naive fixpoint termination!
            let _ = store.add_hyperedge(
                EdgeKind::CodeCalls,
                "calls",
                vec![
                    Participant::new(u, ParticipantRole::Subject),
                    Participant::new(v, ParticipantRole::Object),
                ],
                1.0,
                Opinion::default(),
                BiTemporal::at(now),
            );
        }

        let program = r#"
            reaches(X, Y) :- code_calls(X, Y).
            reaches(X, Z) :- reaches(X, Y), code_calls(Y, Z).
            risky(X) :- reaches(X, Y), has_tag(Y, "unsafe"), !has_tag(X, "audited").
        "#;
        let rules = parse_datalog_rules(program).expect("parse");
        let rep = evaluate_datalog(&store, &rules, &[], now, 1_000).expect("eval");
        assert!(!rep.truncated);

        let risky = rep.query_predicate("risky");
        assert!(risky.iter().any(|f| f.args == vec![a.to_string()]));

        let target_fact = DatalogFact::new("risky", vec![a.to_string()]);
        let proof = rep.explain_fact(&target_fact, 6);
        assert!(proof.contains("rule_3"));
        assert!(proof.contains("EDB base fact"));
    }
}
