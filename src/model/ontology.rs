//! Declarative Domain Ontology Schema (`topoteretes/cognee`-inspired, pure `std` Rust).
//!
//! Grounds hypergraph nodes and relations in a user-defined taxonomy without requiring an LLM:
//! - **`is_a` Type Inheritance**: Transitive hierarchy (`PostgreSQL` `is_a` `RelationalDB`
//!   `is_a` `Database`) with cycle protection.
//! - **Alias Canonicalization**: Maps domain abbreviations (`pg`, `postgres`) to canonical types.
//! - **Zero-LLM Ontological Query Expansion**: Expands abstract type queries (`"relational database"`)
//!   to concrete descendant types & aliases (`"postgresql"`, `"sqlite"`) at search time.
//! - **Schema Relation Validation (Lint Check #11)**: Verifies hyperedges against declared
//!   `(subject_type, predicate, object_type)` constraints using `is_a` subsumption.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::model::{EdgeId, NodeId};

/// Single domain type definition inside an [`OntologySchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OntologyType {
    /// Canonical type name (e.g. `"PostgreSQL"`, `"RelationalDB"`, `"Service"`).
    pub name: String,
    /// Optional superclass (`is_a` parent) in the taxonomy.
    pub parent: Option<String>,
    /// Concise domain description.
    pub description: String,
    /// Synonymous aliases / abbreviations (e.g. `["pg", "postgres"]`).
    pub aliases: Vec<String>,
}

impl OntologyType {
    /// Creates a new domain type with optional `parent` and `aliases`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        parent: Option<impl Into<String>>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            parent: parent.map(Into::into),
            description: description.into(),
            aliases: Vec::new(),
        }
    }

    /// Attaches alias strings mapped to this canonical type.
    #[must_use]
    pub fn with_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.aliases = aliases.into_iter().map(Into::into).collect();
        self
    }
}

/// Allowed typed relation triple `(subject_type, predicate, object_type)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowedRelation {
    /// Required subject type (or any subtype via `is_a`).
    pub subject_type: String,
    /// Normalized predicate/edge label (e.g. `"uses_database"`, `"governed_by"`).
    pub predicate: String,
    /// Required object type (or any subtype via `is_a`).
    pub object_type: String,
}

impl AllowedRelation {
    /// Constructs a relation schema rule.
    #[must_use]
    pub fn new(
        subject_type: impl Into<String>,
        predicate: impl Into<String>,
        object_type: impl Into<String>,
    ) -> Self {
        Self {
            subject_type: subject_type.into(),
            predicate: predicate.into(),
            object_type: object_type.into(),
        }
    }
}

/// A structural violation flagged when an active hyperedge breaks an [`AllowedRelation`] rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OntologyViolation {
    /// Offending hyperedge ID.
    pub edge_id: EdgeId,
    /// Subject node ID.
    pub subject_node: NodeId,
    /// Object node ID.
    pub object_node: NodeId,
    /// Edge predicate/label that triggered the rule.
    pub predicate: String,
    /// Resolved ontological type of the subject node.
    pub subject_type: String,
    /// Resolved ontological type of the object node.
    pub object_type: String,
    /// Concise human-readable diagnostic explaining what constraint failed.
    pub detail: String,
}

/// Declarative domain ontology storing `is_a` type hierarchies, aliases, and relation constraints.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OntologySchema {
    /// Human-readable ontology identifier (e.g. `"enterprise_data"`, `"cloud_architecture"`).
    pub name: String,
    /// Types indexed by canonical lowercase key.
    pub types: BTreeMap<String, OntologyType>,
    /// Allowed typed relation constraints.
    pub allowed_relations: Vec<AllowedRelation>,
}

impl OntologySchema {
    /// Creates an empty named domain ontology.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            types: BTreeMap::new(),
            allowed_relations: Vec::new(),
        }
    }

    /// Returns `true` when no types or relations are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.types.is_empty() && self.allowed_relations.is_empty()
    }

    /// Registers or updates an [`OntologyType`].
    pub fn add_type(&mut self, ty: OntologyType) {
        let key = norm_key(&ty.name);
        if !key.is_empty() {
            self.types.insert(key, ty);
        }
    }

    /// Registers an [`AllowedRelation`] schema constraint.
    pub fn add_relation(&mut self, rel: AllowedRelation) {
        if !rel.predicate.trim().is_empty() {
            self.allowed_relations.push(rel);
        }
    }

    /// Resolves a raw type name or alias to its canonical lowercase type key.
    #[must_use]
    pub fn canonicalize(&self, term: &str) -> Option<String> {
        let needle = norm_key(term);
        if needle.is_empty() {
            return None;
        }
        if self.types.contains_key(&needle) {
            return Some(needle);
        }
        for (key, ty) in &self.types {
            if ty.aliases.iter().any(|a| norm_key(a) == needle) {
                return Some(key.clone());
            }
        }
        None
    }

    /// Returns the cycle-safe transitive `is_a` ancestor chain (including `type_name` itself).
    #[must_use]
    pub fn ancestors(&self, type_name: &str) -> Vec<String> {
        let Some(start) = self.canonicalize(type_name) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut visited = BTreeSet::new();
        let mut cursor = Some(start);
        while let Some(cur) = cursor {
            if !visited.insert(cur.clone()) {
                break;
            }
            out.push(cur.clone());
            cursor = self
                .types
                .get(&cur)
                .and_then(|t| t.parent.as_deref())
                .and_then(|p| self.canonicalize(p));
        }
        out
    }

    /// Returns all cycle-safe transitive subtypes (descendants) of `type_name` (excluding self).
    #[must_use]
    pub fn descendants(&self, type_name: &str) -> Vec<String> {
        let Some(root) = self.canonicalize(type_name) else {
            return Vec::new();
        };
        let mut children_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (key, ty) in &self.types {
            if let Some(parent_key) = ty.parent.as_deref().and_then(|p| self.canonicalize(p)) {
                children_map
                    .entry(parent_key)
                    .or_default()
                    .push(key.clone());
            }
        }
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        seen.insert(root.clone());
        let mut queue = VecDeque::new();
        queue.push_back(root);
        while let Some(cur) = queue.pop_front() {
            if let Some(kids) = children_map.get(&cur) {
                for kid in kids {
                    if seen.insert(kid.clone()) {
                        out.push(kid.clone());
                        queue.push_back(kid.clone());
                    }
                }
            }
        }
        out
    }

    /// Returns `true` if `child` equals `ancestor` or transitively inherits from it via `is_a`.
    #[must_use]
    pub fn is_subtype_of(&self, child: &str, ancestor: &str) -> bool {
        let Some(target) = self.canonicalize(ancestor) else {
            return norm_key(child) == norm_key(ancestor);
        };
        self.ancestors(child).iter().any(|a| a == &target)
    }

    /// Expands a natural-language query with concrete ontological descendants & aliases.
    ///
    /// For example, if `PostgreSQL is_a RelationalDB`, querying `"relational database"`
    /// expands `["postgresql", "postgres", "pg"]` so concrete instances match deterministically.
    #[must_use]
    pub fn expand_query_terms(&self, query: &str) -> Vec<String> {
        if self.types.is_empty() {
            return Vec::new();
        }
        let low_q = query.to_ascii_lowercase();
        let raw_words: Vec<String> = low_q
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .filter(|t| t.len() >= 2)
            .map(ToString::to_string)
            .collect();

        // Build word-boundary single-token set + singularized forms (NEVER raw cross-word substring
        // matching, so short types like "Go", "IO", "AI" never falsely trigger on "algorithm"/"migration"/"email"!).
        let mut word_set = BTreeSet::new();
        for w in &raw_words {
            word_set.insert(w.clone());
            word_set.insert(singularize_word(w));
        }
        // Also collect contiguous 2- and 3-word normalized phrases for multi-word aliases ("relational databases").
        let mut phrase_set = BTreeSet::new();
        for n in [2_usize, 3] {
            for win in raw_words.windows(n) {
                phrase_set.insert(win.join(" "));
                let mut sing = win.to_vec();
                if let Some(last) = sing.last_mut() {
                    *last = singularize_word(last);
                }
                phrase_set.insert(sing.join(" "));
            }
        }

        let matches_term = |term: &str| -> bool {
            let trimmed = term.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                return false;
            }
            if trimmed.contains(' ') {
                let norm_phrase: Vec<String> =
                    trimmed.split_whitespace().map(singularize_word).collect();
                let joined = norm_phrase.join(" ");
                phrase_set.contains(&trimmed) || phrase_set.contains(&joined)
            } else {
                let sing = singularize_word(&trimmed);
                word_set.contains(&trimmed) || word_set.contains(&sing)
            }
        };

        let mut matched_types = BTreeSet::new();
        for (key, ty) in &self.types {
            let spaced_name = camel_to_spaced(&ty.name);
            let hit = matches_term(key)
                || matches_term(&ty.name)
                || (spaced_name.contains(' ') && matches_term(&spaced_name))
                || ty.aliases.iter().any(|a| matches_term(a));
            if hit {
                matched_types.insert(key.clone());
            }
        }

        let mut expansions = BTreeSet::new();
        for mkey in matched_types {
            if let Some(ty) = self.types.get(&mkey) {
                for alias in &ty.aliases {
                    let al = alias.trim().to_ascii_lowercase();
                    if !al.is_empty() && !matches_term(&al) {
                        expansions.insert(al);
                    }
                }
            }
            for desc in self.descendants(&mkey) {
                if let Some(dty) = self.types.get(&desc) {
                    let dn = dty.name.trim().to_ascii_lowercase();
                    if !dn.is_empty() && !matches_term(&dn) {
                        expansions.insert(dn);
                    }
                    for alias in &dty.aliases {
                        let al = alias.trim().to_ascii_lowercase();
                        if !al.is_empty() && !matches_term(&al) {
                            expansions.insert(al);
                        }
                    }
                }
            }
        }
        expansions.into_iter().take(16).collect()
    }

    /// Validates whether `(subject_type, predicate, object_type)` conforms to declared rules.
    ///
    /// Predicates without any declared [`AllowedRelation`] pass vacuously (`true`).
    #[must_use]
    pub fn validate_relation(
        &self,
        subject_type: &str,
        predicate: &str,
        object_type: &str,
    ) -> bool {
        let pred_key = norm_key(predicate);
        let rules: Vec<&AllowedRelation> = self
            .allowed_relations
            .iter()
            .filter(|r| norm_key(&r.predicate) == pred_key)
            .collect();
        if rules.is_empty() {
            return true;
        }
        rules.iter().any(|r| {
            self.is_subtype_of(subject_type, &r.subject_type)
                && self.is_subtype_of(object_type, &r.object_type)
        })
    }

    /// Serializes this ontology to deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let types_arr: Vec<JsonValue> = self
            .types
            .values()
            .map(|t| {
                let mut fields = vec![
                    ("name", JsonValue::String(t.name.clone())),
                    ("description", JsonValue::String(t.description.clone())),
                    (
                        "aliases",
                        JsonValue::Array(
                            t.aliases.iter().cloned().map(JsonValue::String).collect(),
                        ),
                    ),
                ];
                if let Some(ref p) = t.parent {
                    fields.push(("parent", JsonValue::String(p.clone())));
                }
                JsonValue::object(fields)
            })
            .collect();
        let rels_arr: Vec<JsonValue> = self
            .allowed_relations
            .iter()
            .map(|r| {
                JsonValue::object(vec![
                    ("subject_type", JsonValue::String(r.subject_type.clone())),
                    ("predicate", JsonValue::String(r.predicate.clone())),
                    ("object_type", JsonValue::String(r.object_type.clone())),
                ])
            })
            .collect();
        JsonValue::object(vec![
            ("name", JsonValue::String(self.name.clone())),
            ("types", JsonValue::Array(types_arr)),
            ("allowed_relations", JsonValue::Array(rels_arr)),
        ])
    }

    /// Parses an [`OntologySchema`] from JSON string.
    pub fn parse_json(raw: &str) -> Result<Self> {
        let val = JsonValue::parse(raw)?;
        Self::from_json(&val)
    }

    /// Decodes an [`OntologySchema`] from a parsed [`JsonValue`].
    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let name = val
            .field("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("default")
            .to_string();
        let mut schema = Self::new(name);
        if let Some(arr) = val.field("types").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(tname) = item.field("name").and_then(JsonValue::as_str) else {
                    return Err(WikiError::Parse(
                        "ontology type entry missing 'name'".to_string(),
                    ));
                };
                let parent = item
                    .field("parent")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                let description = item
                    .field("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let aliases: Vec<String> = item
                    .field("aliases")
                    .and_then(JsonValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                schema.add_type(OntologyType {
                    name: tname.to_string(),
                    parent,
                    description,
                    aliases,
                });
            }
        }
        if let Some(arr) = val.field("allowed_relations").and_then(JsonValue::as_array) {
            for item in arr {
                if let (Some(sub), Some(pred), Some(obj)) = (
                    item.field("subject_type").and_then(JsonValue::as_str),
                    item.field("predicate").and_then(JsonValue::as_str),
                    item.field("object_type").and_then(JsonValue::as_str),
                ) {
                    schema.add_relation(AllowedRelation::new(sub, pred, obj));
                }
            }
        }
        Ok(schema)
    }
}

fn norm_key(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn singularize_word(word: &str) -> String {
    let w = word.trim();
    if w.len() >= 5 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if w.len() >= 5 && (w.ends_with("ches") || w.ends_with("shes") || w.ends_with("xes")) {
        w[..w.len() - 2].to_string()
    } else if w.len() >= 4 && w.ends_with('s') && !w.ends_with("ss") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

fn camel_to_spaced(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let chars: Vec<char> = s.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if idx > 0 && ch.is_ascii_uppercase() && chars[idx - 1].is_ascii_lowercase() {
            out.push(' ');
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ontology_expands_is_a_hierarchy_and_validates_relations() {
        let mut ont = OntologySchema::new("data_platform");
        ont.add_type(OntologyType::new("Storage", None::<&str>, "Storage layer"));
        ont.add_type(
            OntologyType::new("RelationalDB", Some("Storage"), "SQL database")
                .with_aliases(["relational database", "rdbms"]),
        );
        ont.add_type(
            OntologyType::new("PostgreSQL", Some("RelationalDB"), "Postgres engine")
                .with_aliases(["postgres", "pg"]),
        );
        ont.add_type(OntologyType::new(
            "Service",
            None::<&str>,
            "Application service",
        ));
        ont.add_relation(AllowedRelation::new("Service", "uses_database", "Storage"));

        assert!(ont.is_subtype_of("pg", "Storage"));
        assert!(ont.validate_relation("Service", "uses_database", "PostgreSQL"));
        assert!(!ont.validate_relation("PostgreSQL", "uses_database", "Service"));

        let expanded = ont.expand_query_terms("which relational database backs checkout?");
        assert!(expanded.contains(&"postgresql".to_string()));
        assert!(expanded.contains(&"postgres".to_string()));

        // Lossless JSON roundtrip!
        let parsed =
            OntologySchema::parse_json(&ont.to_json().to_json_string()).expect("roundtrip");
        assert_eq!(parsed, ont);
    }
}
