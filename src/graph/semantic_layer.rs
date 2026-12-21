//! Compiled Relational Semantic Layer, Deterministic SQL Join-Path Planner & Pre-Execution
//! Schema Answerability Gate (`NVIDIA/auto-ontology`-inspired, 100% pure-`std` safe Rust).
//!
//! Bridges physical SQL DDL schemas (tables, columns, `SchemaReferences` foreign keys) and
//! business-level concepts/metrics so AI agents never hallucinate joins, formulas, or nonexistent
//! schema fields:
//! 1. **Business-Term & Certified Metric Catalog (`Draft -> Certified -> Deprecated`):**
//!    Maps human business concepts (`"Monthly Active Revenue"`, `"Customer Region"`) and synonyms
//!    to physical tables, columns, grain, and human-certified SQL expressions.
//! 2. **Deterministic Multi-Table Join-Path Planner (Kou–Markowsky–Berman Steiner Tree):**
//!    Computes the exact minimal deterministic SQL `JOIN` graph over foreign-key relationships
//!    (exact shortest path for 2 tables; KMB metric-closure Steiner tree + canonical leaf pruning
//!    for `>= 3` tables), explicitly flagging **disconnected tables**, **ambiguous multi-path
//!    routes**, and **chasm / many-to-many fan-out traps**.
//! 3. **Pre-Execution Schema Answerability Gate (`check_answerable`):**
//!    Verifies both concept/metric coverage AND join connectivity before SQL generation, returning
//!    `Answerable`, `PartiallyAnswerable`, or `Unanswerable` with closest valid business terms.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::graph::HypergraphStore;
use crate::ingest::parse_sql_schema;
use crate::io::json::JsonValue;
use crate::model::{EdgeKind, NodeId, ParticipantRole, Timestamp};
use crate::retrieval::tokenizer::tokenize;

/// Governance lifecycle state of a semantic business term or certified SQL metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum CertificationStatus {
    /// Auto-synthesized from DDL or drafted by an agent; not yet human-certified.
    #[default]
    Draft,
    /// Verified and approved by a data owner/engineer for production SQL generation.
    Certified,
    /// Retired metric/term that should not be used in new queries.
    Deprecated,
}

impl CertificationStatus {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Certified => "certified",
            Self::Deprecated => "deprecated",
        }
    }

    /// Parses a certification status string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "certified" | "verified" | "approved" => Self::Certified,
            "deprecated" | "retired" => Self::Deprecated,
            _ => Self::Draft,
        }
    }
}

/// Cardinality classification of a foreign-key join edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum JoinCardinality {
    /// Child FK references parent PK (`N:1`, safe fan-in from child to parent).
    #[default]
    ManyToOne,
    /// Child PK is also the FK to parent PK (`1:1`, safe in both directions).
    OneToOne,
    /// Non-unique / bridge join (`M:N`, fan-out hazard in either direction).
    ManyToMany,
}

impl JoinCardinality {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ManyToOne => "many_to_one",
            Self::OneToOne => "one_to_one",
            Self::ManyToMany => "many_to_many",
        }
    }

    /// Parses a cardinality string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "one_to_one" | "1:1" => Self::OneToOne,
            "many_to_many" | "m:n" | "n:m" => Self::ManyToMany,
            _ => Self::ManyToOne,
        }
    }
}

/// Column metadata inside a physical SQL table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnMeta {
    /// Column name (canonical lowercase).
    pub name: String,
    /// SQL data type (e.g. `UUID`, `NUMERIC`, `TEXT`).
    pub col_type: String,
    /// Whether this column is part of the table's primary key.
    pub is_primary_key: bool,
    /// Optional human/business description.
    pub description: String,
}

/// Foreign-key edge linking `from_table.from_column -> to_table.to_column`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ForeignKeyEdge {
    /// Referencing child table.
    pub from_table: String,
    /// Referencing child column.
    pub from_column: String,
    /// Referenced parent table.
    pub to_table: String,
    /// Referenced parent column.
    pub to_column: String,
    /// Inferred or declared join cardinality.
    pub cardinality: JoinCardinality,
}

/// Compiled physical table schema record stored in [`SemanticCatalog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSchemaRecord {
    /// Canonical lowercase table name.
    pub name: String,
    /// Table columns in declaration order.
    pub columns: Vec<ColumnMeta>,
    /// Outgoing foreign keys from this table.
    pub foreign_keys: Vec<ForeignKeyEdge>,
    /// Optional backing hypergraph node ID.
    pub node_id: Option<NodeId>,
    /// Optional DDL source `file:line`.
    pub source_loc: Option<String>,
}

/// Business-level semantic term mapped to physical schema tables/columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BusinessTerm {
    /// Canonical slug ID (e.g., `"customer_region"`).
    pub id: String,
    /// Display name (e.g., `"Customer Region"`).
    pub name: String,
    /// Alternative business phrases / synonyms (e.g., `["buyer territory", "client area"]`).
    pub synonyms: Vec<String>,
    /// Concise business definition.
    pub description: String,
    /// Primary backing physical table.
    pub physical_table: String,
    /// Backing physical columns on `physical_table`.
    pub physical_columns: Vec<String>,
    /// Governance status (`Draft` -> `Certified` -> `Deprecated`).
    pub status: CertificationStatus,
    /// Optional owning team or steward.
    pub owner: Option<String>,
    /// Optional certification timestamp.
    pub certified_at: Option<Timestamp>,
}

/// Human-certified or draft SQL metric definition preventing formula hallucinations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertifiedMetric {
    /// Canonical slug ID (e.g., `"monthly_active_revenue"`).
    pub id: String,
    /// Display name (e.g., `"Monthly Active Revenue"`).
    pub name: String,
    /// Synonyms and abbreviations (e.g., `["mar", "paid revenue"]`).
    pub synonyms: Vec<String>,
    /// Concise metric definition.
    pub description: String,
    /// Canonical SQL aggregation expression (e.g., `"SUM(invoice_lines.extended_price)"`).
    pub sql_expression: String,
    /// Optional mandatory `WHERE` predicate (e.g., `"invoices.status = 'PAID'"`).
    pub filter_clause: Option<String>,
    /// Physical tables required to compute this metric.
    pub required_tables: Vec<String>,
    /// Physical `(table, column)` pairs referenced by this metric.
    pub required_columns: Vec<(String, String)>,
    /// Aggregation grain (e.g., `"invoice_line"`, `"customer_month"`).
    pub grain: String,
    /// Governance status (`Draft` -> `Certified` -> `Deprecated`).
    pub status: CertificationStatus,
    /// Optional steward who certified this formula.
    pub certified_by: Option<String>,
    /// Optional certification timestamp.
    pub certified_at: Option<Timestamp>,
}

/// A single directed join hop emitted by [`SemanticCatalog::plan_join_path`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct JoinStep {
    /// Left-hand table already present in the join tree.
    pub left_table: String,
    /// Join column on `left_table`.
    pub left_column: String,
    /// Newly joined right-hand table.
    pub right_table: String,
    /// Join column on `right_table`.
    pub right_column: String,
    /// Join direction semantics (`"many_to_one"`, `"one_to_many"`, `"one_to_one"`, `"many_to_many"`).
    pub direction: String,
    /// `true` when traversing `parent -> child` (`1:N`) or `M:N`, which can multiply rows.
    pub fans_out: bool,
}

/// Structural hazard warning discovered during SQL join planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JoinWarning {
    /// Chasm / fan-out trap: joining two or more `1:N` child branches through a common parent
    /// table causes Cartesian row duplication if aggregated without pre-aggregation CTEs!
    FanOutTrap {
        /// Shared parent/hub table where diverging `1:N` branches originate.
        hub_table: String,
        /// Diverging fan-out branch child tables.
        branches: Vec<String>,
    },
    /// Multiple distinct minimal foreign-key paths exist between `from` and `to` (e.g.
    /// `billing_address_id` vs `shipping_address_id` or cyclic join routes).
    AmbiguousMultiPath {
        /// Source terminal table.
        from: String,
        /// Destination terminal table.
        to: String,
        /// Count of equal-length minimal paths detected.
        alternative_count: usize,
    },
    /// Explicit many-to-many join edge traversed.
    ManyToManyJoin {
        /// Left table.
        left_table: String,
        /// Right table.
        right_table: String,
    },
}

/// Deterministic output of [`SemanticCatalog::plan_join_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinPathPlan {
    /// Canonical normalized terminal tables requested by the caller.
    pub requested_tables: Vec<String>,
    /// All tables in the resulting Steiner join tree (requested + intermediate bridge tables).
    pub tables_in_plan: Vec<String>,
    /// Ordered SQL join steps starting from `root_table`.
    pub root_table: Option<String>,
    /// Ordered join steps connecting all reachable tables.
    pub joins: Vec<JoinStep>,
    /// `true` if every requested table exists and belongs to a single connected join tree.
    pub connected: bool,
    /// Requested tables missing from the catalog or unreachable via foreign keys.
    pub disconnected_tables: Vec<String>,
    /// Structural warnings (fan-out chasm traps, ambiguous paths, M:N edges).
    pub warnings: Vec<JoinWarning>,
    /// Ready-to-inspect deterministic SQL `FROM ... JOIN ...` skeleton.
    pub rendered_sql_joins: String,
}

/// Pre-execution answerability verdict (`NVIDIA/auto-ontology` answerability gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnswerabilityVerdict {
    /// All requested concepts/metrics map to valid schema assets AND tables are join-connected.
    Answerable,
    /// Some concepts mapped (or metrics are still `Draft`), but gaps or certification warnings exist.
    PartiallyAnswerable,
    /// Required concepts are missing from the schema or tables have no valid join path.
    Unanswerable,
}

impl AnswerabilityVerdict {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Answerable => "answerable",
            Self::PartiallyAnswerable => "partially_answerable",
            Self::Unanswerable => "unanswerable",
        }
    }
}

/// Full structured result returned by [`SemanticCatalog::check_answerable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerabilityReport {
    /// Final pre-execution gate verdict.
    pub verdict: AnswerabilityVerdict,
    /// Matched metric IDs.
    pub matched_metrics: Vec<String>,
    /// Matched business term IDs.
    pub matched_terms: Vec<String>,
    /// Resolved physical tables required to answer the query.
    pub matched_tables: Vec<String>,
    /// Requested concepts/phrases that could not be grounded to any metric, term, table, or column.
    pub missing_concepts: Vec<String>,
    /// Matched metrics that are `Draft` or `Deprecated` when `require_certified_metrics` is set.
    pub uncertified_metrics: Vec<String>,
    /// Deterministic multi-table join plan (when `>= 1` table was resolved).
    pub join_plan: Option<JoinPathPlan>,
    /// Closest available catalog metrics/terms suggested to guide the user or agent.
    pub suggestions: Vec<String>,
    /// Human-readable gate explanation.
    pub reason: String,
}

/// Summary telemetry returned when ingesting SQL DDL into [`SemanticCatalog`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SemanticIngestReport {
    /// Tables registered or updated.
    pub tables_registered: usize,
    /// Foreign-key edges registered.
    pub foreign_keys_registered: usize,
    /// Auto-synthesized draft business terms created.
    pub draft_terms_created: usize,
}

/// Persisted relational semantic layer catalog owned by [`HypergraphStore`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SemanticCatalog {
    /// Physical SQL tables indexed by canonical lowercase table name.
    pub tables: BTreeMap<String, TableSchemaRecord>,
    /// Business terms indexed by canonical slug ID.
    pub terms: BTreeMap<String, BusinessTerm>,
    /// Certified / draft SQL metrics indexed by canonical slug ID.
    pub metrics: BTreeMap<String, CertifiedMetric>,
}

impl SemanticCatalog {
    /// Creates an empty semantic catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no tables, terms, or metrics are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty() && self.terms.is_empty() && self.metrics.is_empty()
    }

    /// Parses SQL DDL (`CREATE TABLE ... REFERENCES ...`) into physical table records,
    /// inferred join-cardinality FK edges, and auto-synthesized `Draft` business terms.
    pub fn ingest_sql_ddl(&mut self, rel_path: &str, sql: &str) -> SemanticIngestReport {
        let parsed = parse_sql_schema(rel_path, sql);
        let mut report = SemanticIngestReport::default();

        for tbl in parsed {
            let tname = canonical_ident(&tbl.name);
            if tname.is_empty() {
                continue;
            }
            let pk_cols: BTreeSet<String> = tbl
                .columns
                .iter()
                .filter(|c| c.is_primary_key)
                .map(|c| canonical_ident(&c.name))
                .collect();

            let columns: Vec<ColumnMeta> = tbl
                .columns
                .iter()
                .map(|c| ColumnMeta {
                    name: canonical_ident(&c.name),
                    col_type: c.col_type.clone(),
                    is_primary_key: c.is_primary_key,
                    description: String::new(),
                })
                .collect();

            let foreign_keys: Vec<ForeignKeyEdge> = tbl
                .foreign_keys
                .iter()
                .map(|fk| {
                    let from_col = canonical_ident(&fk.column);
                    let to_table = canonical_ident(&fk.target_table);
                    let to_col = canonical_ident(&fk.target_column);
                    let cardinality = if pk_cols.len() == 1 && pk_cols.contains(&from_col) {
                        JoinCardinality::OneToOne
                    } else {
                        JoinCardinality::ManyToOne
                    };
                    ForeignKeyEdge {
                        from_table: tname.clone(),
                        from_column: from_col,
                        to_table,
                        to_column: to_col,
                        cardinality,
                    }
                })
                .collect();

            report.foreign_keys_registered += foreign_keys.len();

            // Auto-synthesize a Draft business term per table if not already curated.
            let table_term_id = canonical_slug(&tname);
            if !self.terms.contains_key(&table_term_id) {
                let display = humanize_ident(&tname);
                let col_names: Vec<String> = columns.iter().map(|c| c.name.clone()).collect();
                self.terms.insert(
                    table_term_id.clone(),
                    BusinessTerm {
                        id: table_term_id,
                        name: display.clone(),
                        synonyms: vec![tname.clone()],
                        description: format!("Auto-compiled table concept for `{tname}`"),
                        physical_table: tname.clone(),
                        physical_columns: col_names,
                        status: CertificationStatus::Draft,
                        owner: None,
                        certified_at: None,
                    },
                );
                report.draft_terms_created += 1;
            }

            // Auto-synthesize Draft terms for meaningful non-id columns (`table_column`).
            for col in &columns {
                if col.name == "id" || col.name.ends_with("_id") {
                    continue;
                }
                let col_term_id = canonical_slug(&format!("{tname}_{}", col.name));
                if !self.terms.contains_key(&col_term_id) {
                    let display =
                        format!("{} {}", humanize_ident(&tname), humanize_ident(&col.name));
                    self.terms.insert(
                        col_term_id.clone(),
                        BusinessTerm {
                            id: col_term_id,
                            name: display,
                            synonyms: vec![
                                format!("{tname}.{}", col.name),
                                humanize_ident(&col.name).to_ascii_lowercase(),
                            ],
                            description: format!(
                                "Auto-compiled column attribute `{tname}.{}` ({})",
                                col.name, col.col_type
                            ),
                            physical_table: tname.clone(),
                            physical_columns: vec![col.name.clone()],
                            status: CertificationStatus::Draft,
                            owner: None,
                            certified_at: None,
                        },
                    );
                    report.draft_terms_created += 1;
                }
            }

            self.tables.insert(
                tname.clone(),
                TableSchemaRecord {
                    name: tname,
                    columns,
                    foreign_keys,
                    node_id: None,
                    source_loc: Some(tbl.location),
                },
            );
            report.tables_registered += 1;
        }

        report
    }

    /// Compiles tables, columns, and `EdgeKind::SchemaReferences` foreign keys already present in
    /// `store` into this [`SemanticCatalog`].
    pub fn compile_from_store(&mut self, store: &HypergraphStore) -> SemanticIngestReport {
        let mut report = SemanticIngestReport::default();
        let mut node_to_table: BTreeMap<NodeId, String> = BTreeMap::new();

        for node in store.nodes() {
            let is_sql_table = node.tags.iter().any(|t| t.eq_ignore_ascii_case("table"))
                || node
                    .okf_type
                    .as_deref()
                    .is_some_and(|t| t.eq_ignore_ascii_case("table"))
                || node.title.starts_with("Table ")
                || node.content.full.starts_with("SQL table `");
            if !is_sql_table {
                continue;
            }
            let raw_name = node
                .title
                .strip_prefix("Table ")
                .unwrap_or(&node.title)
                .trim();
            let tname = canonical_ident(raw_name);
            if tname.is_empty() {
                continue;
            }
            node_to_table.insert(node.id, tname.clone());

            let columns = parse_columns_from_node_body(&node.content.full);
            let entry = self
                .tables
                .entry(tname.clone())
                .or_insert_with(|| TableSchemaRecord {
                    name: tname.clone(),
                    columns: columns.clone(),
                    foreign_keys: Vec::new(),
                    node_id: Some(node.id),
                    source_loc: node.source_loc.clone(),
                });
            if entry.columns.is_empty() && !columns.is_empty() {
                entry.columns = columns;
            }
            entry.node_id = Some(node.id);
            report.tables_registered += 1;
        }

        // Wire `SchemaReferences` hyperedges into table foreign keys.
        for edge in store.edges() {
            if edge.kind != EdgeKind::SchemaReferences {
                continue;
            }
            let subj = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Subject)
                .or_else(|| edge.participants.first());
            let obj = edge
                .participants
                .iter()
                .find(|p| p.role == ParticipantRole::Object)
                .or_else(|| edge.participants.get(1));
            let (Some(s), Some(o)) = (subj, obj) else {
                continue;
            };
            let (Some(from_table), Some(to_table)) = (
                node_to_table.get(&s.node).cloned(),
                node_to_table.get(&o.node).cloned(),
            ) else {
                continue;
            };
            if from_table == to_table {
                continue;
            }
            let col = edge
                .label
                .strip_prefix("fk:")
                .and_then(|rest| rest.split("->").next())
                .map(canonical_ident)
                .filter(|c| !c.is_empty())
                .unwrap_or_else(|| format!("{to_table}_id"));
            let fk = ForeignKeyEdge {
                from_table: from_table.clone(),
                from_column: col,
                to_table: to_table.clone(),
                to_column: "id".to_string(),
                cardinality: JoinCardinality::ManyToOne,
            };
            if let Some(tbl) = self.tables.get_mut(&from_table)
                && !tbl.foreign_keys.contains(&fk)
            {
                tbl.foreign_keys.push(fk);
                report.foreign_keys_registered += 1;
            }
        }

        report
    }

    /// Inserts or replaces a physical [`TableSchemaRecord`].
    pub fn upsert_table(&mut self, mut table: TableSchemaRecord) {
        table.name = canonical_ident(&table.name);
        self.tables.insert(table.name.clone(), table);
    }

    /// Inserts or replaces a [`BusinessTerm`].
    pub fn upsert_term(&mut self, mut term: BusinessTerm) {
        if term.id.trim().is_empty() {
            term.id = canonical_slug(&term.name);
        } else {
            term.id = canonical_slug(&term.id);
        }
        term.physical_table = canonical_ident(&term.physical_table);
        self.terms.insert(term.id.clone(), term);
    }

    /// Promotes a business term to [`CertificationStatus::Certified`].
    pub fn certify_term(&mut self, id: &str, owner: &str, now: Timestamp) -> bool {
        let key = canonical_slug(id);
        if let Some(t) = self.terms.get_mut(&key) {
            t.status = CertificationStatus::Certified;
            t.owner = Some(owner.trim().to_string());
            t.certified_at = Some(now);
            return true;
        }
        false
    }

    /// Inserts or replaces a [`CertifiedMetric`].
    pub fn upsert_metric(&mut self, mut metric: CertifiedMetric) {
        if metric.id.trim().is_empty() {
            metric.id = canonical_slug(&metric.name);
        } else {
            metric.id = canonical_slug(&metric.id);
        }
        metric.required_tables = metric
            .required_tables
            .into_iter()
            .map(|t| canonical_ident(&t))
            .filter(|t| !t.is_empty())
            .collect();
        self.metrics.insert(metric.id.clone(), metric);
    }

    /// Promotes a metric to [`CertificationStatus::Certified`].
    pub fn certify_metric(&mut self, id: &str, certifier: &str, now: Timestamp) -> bool {
        let key = canonical_slug(id);
        if let Some(m) = self.metrics.get_mut(&key) {
            m.status = CertificationStatus::Certified;
            m.certified_by = Some(certifier.trim().to_string());
            m.certified_at = Some(now);
            return true;
        }
        false
    }

    /// Marks a metric as [`CertificationStatus::Deprecated`].
    pub fn deprecate_metric(&mut self, id: &str) -> bool {
        let key = canonical_slug(id);
        if let Some(m) = self.metrics.get_mut(&key) {
            m.status = CertificationStatus::Deprecated;
            return true;
        }
        false
    }

    /// Computes a deterministic minimal multi-table SQL `JOIN` plan across `requested_tables`
    /// using BFS shortest path (`k = 2`) and Kou–Markowsky–Berman metric-closure Steiner tree
    /// (`k >= 3`), plus fan-out chasm-trap and ambiguous-multi-path warnings.
    #[must_use]
    pub fn plan_join_path(&self, requested_tables: &[&str]) -> JoinPathPlan {
        let mut req_set = BTreeSet::new();
        for &raw in requested_tables {
            let norm = canonical_ident(raw);
            if !norm.is_empty() {
                req_set.insert(norm);
            }
        }
        let requested: Vec<String> = req_set.iter().cloned().collect();

        let mut missing_or_disconnected = Vec::new();
        let mut present_terminals = Vec::new();
        for t in &requested {
            if self.tables.contains_key(t) {
                present_terminals.push(t.clone());
            } else {
                missing_or_disconnected.push(t.clone());
            }
        }

        if present_terminals.is_empty() {
            return JoinPathPlan {
                requested_tables: requested,
                tables_in_plan: Vec::new(),
                root_table: None,
                joins: Vec::new(),
                connected: false,
                disconnected_tables: missing_or_disconnected,
                warnings: Vec::new(),
                rendered_sql_joins: String::new(),
            };
        }

        if present_terminals.len() == 1 {
            let only = present_terminals[0].clone();
            return JoinPathPlan {
                requested_tables: requested,
                tables_in_plan: vec![only.clone()],
                root_table: Some(only.clone()),
                joins: Vec::new(),
                connected: missing_or_disconnected.is_empty(),
                disconnected_tables: missing_or_disconnected,
                warnings: Vec::new(),
                rendered_sql_joins: format!("FROM {only}"),
            };
        }

        // Build deterministic undirected FK adjacency list preserving directed semantics.
        let adj = self.build_join_adjacency();

        // Step 1: All-pairs shortest paths among present terminal tables.
        let k = present_terminals.len();
        let mut pair_paths: BTreeMap<(usize, usize), Vec<UndirectedFkStep>> = BTreeMap::new();
        let mut warnings: Vec<JoinWarning> = Vec::new();
        let mut comp_dsu = DisjointSet::new(k);

        for i in 0..k {
            for j in (i + 1)..k {
                let (path_opt, alt_count) =
                    bfs_shortest_fk_path(&adj, &present_terminals[i], &present_terminals[j]);
                if let Some(path) = path_opt {
                    comp_dsu.union(i, j);
                    if alt_count > 1 {
                        warnings.push(JoinWarning::AmbiguousMultiPath {
                            from: present_terminals[i].clone(),
                            to: present_terminals[j].clone(),
                            alternative_count: alt_count,
                        });
                    }
                    pair_paths.insert((i, j), path);
                }
            }
        }

        // Choose the primary connected component: largest terminal count first, breaking ties by
        // highest total FK connectivity in the catalog, then canonical table name!
        let mut comp_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for idx in 0..k {
            let root = comp_dsu.find(idx);
            comp_members.entry(root).or_default().push(idx);
        }
        let primary_comp: BTreeSet<usize> = comp_members
            .into_values()
            .max_by(|a, b| {
                let deg_a: usize = a
                    .iter()
                    .map(|&idx| adj.get(&present_terminals[idx]).map_or(0, Vec::len))
                    .sum();
                let deg_b: usize = b
                    .iter()
                    .map(|&idx| adj.get(&present_terminals[idx]).map_or(0, Vec::len))
                    .sum();
                a.len()
                    .cmp(&b.len())
                    .then_with(|| deg_a.cmp(&deg_b))
                    .then_with(|| b[0].cmp(&a[0]))
            })
            .unwrap_or_default()
            .into_iter()
            .collect();

        // Check full terminal connectivity against the primary component.
        for (idx, tbl) in present_terminals.iter().enumerate() {
            if !primary_comp.contains(&idx) {
                missing_or_disconnected.push(tbl.clone());
            }
        }
        missing_or_disconnected.sort();
        missing_or_disconnected.dedup();

        // Filter to the primary connected component.
        let active_indices: Vec<usize> = primary_comp.into_iter().collect();
        if active_indices.len() == 1 {
            let root = present_terminals[active_indices[0]].clone();
            return JoinPathPlan {
                requested_tables: requested,
                tables_in_plan: vec![root.clone()],
                root_table: Some(root.clone()),
                joins: Vec::new(),
                connected: false,
                disconnected_tables: missing_or_disconnected,
                warnings,
                rendered_sql_joins: format!("FROM {root}"),
            };
        }

        // Step 2: Metric-closure Kruskal MST over reachable terminals (KMB Steiner step 1-2).
        let mut closure_edges: Vec<(usize, usize, usize)> = Vec::new();
        for a_pos in 0..active_indices.len() {
            for b_pos in (a_pos + 1)..active_indices.len() {
                let u = active_indices[a_pos];
                let v = active_indices[b_pos];
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(path) = pair_paths.get(&key) {
                    closure_edges.push((path.len(), key.0, key.1));
                }
            }
        }
        closure_edges.sort_unstable();

        let mut dsu = DisjointSet::new(k);
        let mut selected_fk_edges: BTreeSet<CanonicalUndirectedEdge> = BTreeSet::new();
        let mut steiner_nodes: BTreeSet<String> = BTreeSet::new();
        for &idx in &active_indices {
            steiner_nodes.insert(present_terminals[idx].clone());
        }

        for (_dist, u, v) in closure_edges {
            if dsu.union(u, v)
                && let Some(path) = pair_paths.get(&(u, v))
            {
                for step in path {
                    steiner_nodes.insert(step.from.clone());
                    steiner_nodes.insert(step.to.clone());
                    selected_fk_edges.insert(step.canonical_key());
                }
            }
        }

        // Step 3: Build spanning tree on induced subgraph (eliminating any cycles from overlapping paths)
        // and iteratively prune non-terminal degree-1 leaves (KMB Steiner step 3-4).
        let node_list: Vec<String> = steiner_nodes.iter().cloned().collect();
        let node_to_idx: BTreeMap<String, usize> = node_list
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        let mut sub_dsu = DisjointSet::new(node_list.len());
        let mut tree_edges: Vec<CanonicalUndirectedEdge> = Vec::new();
        for e in selected_fk_edges {
            if let (Some(&ui), Some(&vi)) =
                (node_to_idx.get(&e.a_table), node_to_idx.get(&e.b_table))
                && sub_dsu.union(ui, vi)
            {
                tree_edges.push(e);
            }
        }

        let terminal_set: BTreeSet<String> = active_indices
            .iter()
            .map(|&idx| present_terminals[idx].clone())
            .collect();
        loop {
            let mut deg: BTreeMap<String, usize> = BTreeMap::new();
            for e in &tree_edges {
                *deg.entry(e.a_table.clone()).or_insert(0) += 1;
                *deg.entry(e.b_table.clone()).or_insert(0) += 1;
            }
            let leaf_to_prune = deg
                .iter()
                .find(|(tbl, d)| **d == 1 && !terminal_set.contains(*tbl))
                .map(|(tbl, _)| tbl.clone());
            if let Some(leaf) = leaf_to_prune {
                tree_edges.retain(|e| e.a_table != leaf && e.b_table != leaf);
            } else {
                break;
            }
        }

        // Step 4: Choose the best root table (prefer a "fact" / leaf child table with outgoing
        // ManyToOne FKs so joins flow naturally child -> parent rather than fanning out!).
        let mut plan_tables: BTreeSet<String> = terminal_set;
        for e in &tree_edges {
            plan_tables.insert(e.a_table.clone());
            plan_tables.insert(e.b_table.clone());
        }
        let root_table = pick_root_table(&plan_tables, &tree_edges);

        // Step 5: Orient joins via deterministic BFS from `root_table` + detect fan-out chasm traps!
        let mut joins = Vec::new();
        let mut visited = BTreeSet::from([root_table.clone()]);
        let mut queue = VecDeque::from([root_table.clone()]);
        let mut fanout_children_by_hub: BTreeMap<String, Vec<String>> = BTreeMap::new();

        while let Some(curr) = queue.pop_front() {
            let mut neighbors: Vec<JoinStep> = Vec::new();
            for e in &tree_edges {
                if e.a_table == curr && !visited.contains(&e.b_table) {
                    neighbors.push(orient_join_step(e, true));
                } else if e.b_table == curr && !visited.contains(&e.a_table) {
                    neighbors.push(orient_join_step(e, false));
                }
            }
            neighbors.sort();
            for step in neighbors {
                if visited.insert(step.right_table.clone()) {
                    if step.direction == "many_to_many" {
                        warnings.push(JoinWarning::ManyToManyJoin {
                            left_table: step.left_table.clone(),
                            right_table: step.right_table.clone(),
                        });
                    }
                    queue.push_back(step.right_table.clone());
                    joins.push(step);
                }
            }
        }

        // Chasm / fan-out trap detection (root-independent structural check!):
        // Whenever any table `H` in the join tree has >= 2 distinct child tables pointing into `H`
        // via ManyToOne FKs (i.e. `child_1 -> H <- child_2`), joining across `H` creates a 1:N x 1:N
        // Cartesian fan-out hazard!
        for e in &tree_edges {
            if e.cardinality == JoinCardinality::ManyToOne {
                // `e.child_table` points to `e.parent_table` (the hub).
                fanout_children_by_hub
                    .entry(e.parent_table.clone())
                    .or_default()
                    .push(e.child_table.clone());
            }
        }
        for (hub, mut branches) in fanout_children_by_hub {
            branches.sort();
            branches.dedup();
            if branches.len() >= 2 {
                warnings.push(JoinWarning::FanOutTrap {
                    hub_table: hub,
                    branches,
                });
            }
        }

        let mut rendered = format!("FROM {root_table}");
        for j in &joins {
            let _ = write!(
                rendered,
                "\nJOIN {} ON {}.{} = {}.{}",
                j.right_table, j.left_table, j.left_column, j.right_table, j.right_column
            );
        }

        JoinPathPlan {
            requested_tables: requested,
            tables_in_plan: plan_tables.into_iter().collect(),
            root_table: Some(root_table),
            joins,
            connected: missing_or_disconnected.is_empty(),
            disconnected_tables: missing_or_disconnected,
            warnings,
            rendered_sql_joins: rendered,
        }
    }

    /// Pre-execution **Schema Answerability Gate** (`NVIDIA/auto-ontology`-inspired).
    ///
    /// Resolves `requested_concepts` (or extracts query concepts from `query` when empty) against
    /// all registered metrics, business terms, tables, and columns, verifies certification when
    /// `require_certified_metrics` is enabled, and proves multi-table FK join connectivity.
    #[must_use]
    pub fn check_answerable(
        &self,
        query: &str,
        requested_concepts: &[String],
        require_certified_metrics: bool,
    ) -> AnswerabilityReport {
        let mut matched_metrics = BTreeSet::new();
        let mut matched_terms = BTreeSet::new();
        let mut matched_tables = BTreeSet::new();
        let mut missing_concepts = Vec::new();
        let mut uncertified_metrics = BTreeSet::new();

        let probe_phrases: Vec<String> = if requested_concepts.is_empty() {
            extract_query_concept_probes(query)
        } else {
            requested_concepts
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };

        // Always also run whole-query phrase containment against metrics & multi-word terms.
        let q_low = normalize_phrase(query);
        for metric in self.metrics.values() {
            if metric_matches_phrase(metric, &q_low) {
                matched_metrics.insert(metric.id.clone());
                for t in &metric.required_tables {
                    matched_tables.insert(t.clone());
                }
                if require_certified_metrics && metric.status != CertificationStatus::Certified {
                    uncertified_metrics.insert(metric.id.clone());
                }
            }
        }
        for term in self.terms.values() {
            if term_matches_phrase(term, &q_low) {
                matched_terms.insert(term.id.clone());
                if !term.physical_table.is_empty() {
                    matched_tables.insert(term.physical_table.clone());
                }
            }
        }

        // Verify every individual concept probe resolves to a metric, term, table, or column.
        for concept in &probe_phrases {
            let norm = normalize_phrase(concept);
            if norm.is_empty() {
                continue;
            }
            let mut hit = false;

            for metric in self.metrics.values() {
                if metric_matches_concept(metric, &norm) {
                    matched_metrics.insert(metric.id.clone());
                    for t in &metric.required_tables {
                        matched_tables.insert(t.clone());
                    }
                    if require_certified_metrics && metric.status != CertificationStatus::Certified
                    {
                        uncertified_metrics.insert(metric.id.clone());
                    }
                    hit = true;
                }
            }
            for term in self.terms.values() {
                if term_matches_concept(term, &norm) {
                    matched_terms.insert(term.id.clone());
                    if !term.physical_table.is_empty() {
                        matched_tables.insert(term.physical_table.clone());
                    }
                    hit = true;
                }
            }
            for tbl in self.tables.values() {
                if tbl.name == norm
                    || normalize_phrase(&humanize_ident(&tbl.name)) == norm
                    || tbl.columns.iter().any(|c| {
                        c.name == norm
                            || format!("{}.{}", tbl.name, c.name) == norm
                            || normalize_phrase(&humanize_ident(&c.name)) == norm
                    })
                {
                    matched_tables.insert(tbl.name.clone());
                    hit = true;
                }
            }

            if !hit {
                missing_concepts.push(concept.clone());
            }
        }

        let table_refs: Vec<&str> = matched_tables.iter().map(String::as_str).collect();
        let join_plan = if table_refs.is_empty() {
            None
        } else {
            Some(self.plan_join_path(&table_refs))
        };

        let suggestions = self.suggest_closest_assets(query, &missing_concepts, 5);
        let join_disconnected = join_plan.as_ref().is_some_and(|p| !p.connected);
        let has_any_grounding =
            !matched_metrics.is_empty() || !matched_terms.is_empty() || !matched_tables.is_empty();

        let (verdict, reason) = if !has_any_grounding {
            (
                AnswerabilityVerdict::Unanswerable,
                format!(
                    "No schema tables, business terms, or certified metrics matched ({} unmapped concepts).",
                    missing_concepts.len()
                ),
            )
        } else if join_disconnected {
            let disc = join_plan
                .as_ref()
                .map_or_default(|p| p.disconnected_tables.join(", "));
            (
                AnswerabilityVerdict::Unanswerable,
                format!(
                    "Required tables are not join-connected via foreign keys (disconnected: {disc})."
                ),
            )
        } else if !missing_concepts.is_empty() {
            let v = if requested_concepts.is_empty() {
                AnswerabilityVerdict::PartiallyAnswerable
            } else {
                AnswerabilityVerdict::Unanswerable
            };
            (
                v,
                format!(
                    "Unmapped requested concepts absent from semantic layer: {}.",
                    missing_concepts.join(", ")
                ),
            )
        } else if !uncertified_metrics.is_empty() {
            (
                AnswerabilityVerdict::PartiallyAnswerable,
                format!(
                    "Matched metrics require human certification before execution: {}.",
                    uncertified_metrics
                        .iter()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        } else {
            let warn_note = join_plan
                .as_ref()
                .filter(|p| !p.warnings.is_empty())
                .map_or(String::new(), |p| {
                    format!(
                        " ({} join warning(s) flagged — pre-aggregate fan-out branches)",
                        p.warnings.len()
                    )
                });
            (
                AnswerabilityVerdict::Answerable,
                format!(
                    "All requested concepts grounded across {} connected table(s).{warn_note}",
                    matched_tables.len()
                ),
            )
        };

        AnswerabilityReport {
            verdict,
            matched_metrics: matched_metrics.into_iter().collect(),
            matched_terms: matched_terms.into_iter().collect(),
            matched_tables: matched_tables.into_iter().collect(),
            missing_concepts,
            uncertified_metrics: uncertified_metrics.into_iter().collect(),
            join_plan,
            suggestions,
            reason,
        }
    }

    /// Serializes this [`SemanticCatalog`] to a deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let tables: Vec<JsonValue> = self
            .tables
            .values()
            .map(|t| {
                let cols: Vec<JsonValue> = t
                    .columns
                    .iter()
                    .map(|c| {
                        JsonValue::object(vec![
                            ("name", JsonValue::String(c.name.clone())),
                            ("col_type", JsonValue::String(c.col_type.clone())),
                            ("is_primary_key", JsonValue::Bool(c.is_primary_key)),
                            ("description", JsonValue::String(c.description.clone())),
                        ])
                    })
                    .collect();
                let fks: Vec<JsonValue> = t
                    .foreign_keys
                    .iter()
                    .map(|fk| {
                        JsonValue::object(vec![
                            ("from_table", JsonValue::String(fk.from_table.clone())),
                            ("from_column", JsonValue::String(fk.from_column.clone())),
                            ("to_table", JsonValue::String(fk.to_table.clone())),
                            ("to_column", JsonValue::String(fk.to_column.clone())),
                            (
                                "cardinality",
                                JsonValue::String(fk.cardinality.as_str().to_string()),
                            ),
                        ])
                    })
                    .collect();
                let mut fields = vec![
                    ("name", JsonValue::String(t.name.clone())),
                    ("columns", JsonValue::Array(cols)),
                    ("foreign_keys", JsonValue::Array(fks)),
                ];
                if let Some(nid) = t.node_id {
                    fields.push(("node_id", JsonValue::Number(nid.raw() as f64)));
                }
                if let Some(ref loc) = t.source_loc {
                    fields.push(("source_loc", JsonValue::String(loc.clone())));
                }
                JsonValue::object(fields)
            })
            .collect();

        let terms: Vec<JsonValue> = self
            .terms
            .values()
            .map(|t| {
                let mut fields = vec![
                    ("id", JsonValue::String(t.id.clone())),
                    ("name", JsonValue::String(t.name.clone())),
                    (
                        "synonyms",
                        JsonValue::Array(
                            t.synonyms.iter().cloned().map(JsonValue::String).collect(),
                        ),
                    ),
                    ("description", JsonValue::String(t.description.clone())),
                    (
                        "physical_table",
                        JsonValue::String(t.physical_table.clone()),
                    ),
                    (
                        "physical_columns",
                        JsonValue::Array(
                            t.physical_columns
                                .iter()
                                .cloned()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    ("status", JsonValue::String(t.status.as_str().to_string())),
                ];
                if let Some(ref o) = t.owner {
                    fields.push(("owner", JsonValue::String(o.clone())));
                }
                if let Some(ts) = t.certified_at {
                    fields.push(("certified_at", JsonValue::Number(ts.raw() as f64)));
                }
                JsonValue::object(fields)
            })
            .collect();

        let metrics: Vec<JsonValue> = self
            .metrics
            .values()
            .map(|m| {
                let req_cols: Vec<JsonValue> = m
                    .required_columns
                    .iter()
                    .map(|(tbl, col)| {
                        JsonValue::Array(vec![
                            JsonValue::String(tbl.clone()),
                            JsonValue::String(col.clone()),
                        ])
                    })
                    .collect();
                let mut fields = vec![
                    ("id", JsonValue::String(m.id.clone())),
                    ("name", JsonValue::String(m.name.clone())),
                    (
                        "synonyms",
                        JsonValue::Array(
                            m.synonyms.iter().cloned().map(JsonValue::String).collect(),
                        ),
                    ),
                    ("description", JsonValue::String(m.description.clone())),
                    (
                        "sql_expression",
                        JsonValue::String(m.sql_expression.clone()),
                    ),
                    (
                        "required_tables",
                        JsonValue::Array(
                            m.required_tables
                                .iter()
                                .cloned()
                                .map(JsonValue::String)
                                .collect(),
                        ),
                    ),
                    ("required_columns", JsonValue::Array(req_cols)),
                    ("grain", JsonValue::String(m.grain.clone())),
                    ("status", JsonValue::String(m.status.as_str().to_string())),
                ];
                if let Some(ref fc) = m.filter_clause {
                    fields.push(("filter_clause", JsonValue::String(fc.clone())));
                }
                if let Some(ref cb) = m.certified_by {
                    fields.push(("certified_by", JsonValue::String(cb.clone())));
                }
                if let Some(ts) = m.certified_at {
                    fields.push(("certified_at", JsonValue::Number(ts.raw() as f64)));
                }
                JsonValue::object(fields)
            })
            .collect();

        JsonValue::object(vec![
            ("tables", JsonValue::Array(tables)),
            ("terms", JsonValue::Array(terms)),
            ("metrics", JsonValue::Array(metrics)),
        ])
    }

    /// Parses a [`SemanticCatalog`] from a persisted [`JsonValue`].
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Self {
        let mut cat = Self::new();
        if let Some(arr) = val.field("tables").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(name) = item.field("name").and_then(JsonValue::as_str) else {
                    continue;
                };
                let columns = item
                    .field("columns")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|a| {
                        a.iter()
                            .filter_map(|c| {
                                Some(ColumnMeta {
                                    name: c.field("name")?.as_str()?.to_string(),
                                    col_type: c
                                        .field("col_type")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("TEXT")
                                        .to_string(),
                                    is_primary_key: c
                                        .field("is_primary_key")
                                        .and_then(JsonValue::as_bool)
                                        .unwrap_or(false),
                                    description: c
                                        .field("description")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("")
                                        .to_string(),
                                })
                            })
                            .collect()
                    });
                let foreign_keys = item
                    .field("foreign_keys")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|a| {
                        a.iter()
                            .filter_map(|fk| {
                                Some(ForeignKeyEdge {
                                    from_table: fk.field("from_table")?.as_str()?.to_string(),
                                    from_column: fk.field("from_column")?.as_str()?.to_string(),
                                    to_table: fk.field("to_table")?.as_str()?.to_string(),
                                    to_column: fk.field("to_column")?.as_str()?.to_string(),
                                    cardinality: fk
                                        .field("cardinality")
                                        .and_then(JsonValue::as_str)
                                        .map_or(
                                            JoinCardinality::ManyToOne,
                                            JoinCardinality::parse_str,
                                        ),
                                })
                            })
                            .collect()
                    });
                let node_id = item
                    .field("node_id")
                    .and_then(JsonValue::as_u64)
                    .map(NodeId);
                let source_loc = item
                    .field("source_loc")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                cat.upsert_table(TableSchemaRecord {
                    name: name.to_string(),
                    columns,
                    foreign_keys,
                    node_id,
                    source_loc,
                });
            }
        }
        if let Some(arr) = val.field("terms").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(id) = item.field("id").and_then(JsonValue::as_str) else {
                    continue;
                };
                let name = item
                    .field("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(id)
                    .to_string();
                let synonyms = json_str_vec(item.field("synonyms"));
                let description = item
                    .field("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let physical_table = item
                    .field("physical_table")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let physical_columns = json_str_vec(item.field("physical_columns"));
                let status = item
                    .field("status")
                    .and_then(JsonValue::as_str)
                    .map_or(CertificationStatus::Draft, CertificationStatus::parse_str);
                let owner = item
                    .field("owner")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                let certified_at = item
                    .field("certified_at")
                    .and_then(JsonValue::as_u64)
                    .map(Timestamp::new);
                cat.upsert_term(BusinessTerm {
                    id: id.to_string(),
                    name,
                    synonyms,
                    description,
                    physical_table,
                    physical_columns,
                    status,
                    owner,
                    certified_at,
                });
            }
        }
        if let Some(arr) = val.field("metrics").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(id) = item.field("id").and_then(JsonValue::as_str) else {
                    continue;
                };
                let name = item
                    .field("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(id)
                    .to_string();
                let synonyms = json_str_vec(item.field("synonyms"));
                let description = item
                    .field("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let sql_expression = item
                    .field("sql_expression")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let filter_clause = item
                    .field("filter_clause")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                let required_tables = json_str_vec(item.field("required_tables"));
                let required_columns = item
                    .field("required_columns")
                    .and_then(JsonValue::as_array)
                    .map_or_default(|a| {
                        a.iter()
                            .filter_map(|pair| {
                                let items = pair.as_array()?;
                                Some((
                                    items.first()?.as_str()?.to_string(),
                                    items.get(1)?.as_str()?.to_string(),
                                ))
                            })
                            .collect()
                    });
                let grain = item
                    .field("grain")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let status = item
                    .field("status")
                    .and_then(JsonValue::as_str)
                    .map_or(CertificationStatus::Draft, CertificationStatus::parse_str);
                let certified_by = item
                    .field("certified_by")
                    .and_then(JsonValue::as_str)
                    .map(ToString::to_string);
                let certified_at = item
                    .field("certified_at")
                    .and_then(JsonValue::as_u64)
                    .map(Timestamp::new);
                cat.upsert_metric(CertifiedMetric {
                    id: id.to_string(),
                    name,
                    synonyms,
                    description,
                    sql_expression,
                    filter_clause,
                    required_tables,
                    required_columns,
                    grain,
                    status,
                    certified_by,
                    certified_at,
                });
            }
        }
        cat
    }

    fn build_join_adjacency(&self) -> BTreeMap<String, Vec<UndirectedFkStep>> {
        let mut adj: BTreeMap<String, Vec<UndirectedFkStep>> = BTreeMap::new();
        for tbl in self.tables.values() {
            for fk in &tbl.foreign_keys {
                if !self.tables.contains_key(&fk.to_table) || fk.from_table == fk.to_table {
                    continue;
                }
                let fwd = UndirectedFkStep {
                    from: fk.from_table.clone(),
                    from_col: fk.from_column.clone(),
                    to: fk.to_table.clone(),
                    to_col: fk.to_column.clone(),
                    child_table: fk.from_table.clone(),
                    child_col: fk.from_column.clone(),
                    parent_table: fk.to_table.clone(),
                    parent_col: fk.to_column.clone(),
                    cardinality: fk.cardinality,
                };
                let rev = UndirectedFkStep {
                    from: fk.to_table.clone(),
                    from_col: fk.to_column.clone(),
                    to: fk.from_table.clone(),
                    to_col: fk.from_column.clone(),
                    child_table: fk.from_table.clone(),
                    child_col: fk.from_column.clone(),
                    parent_table: fk.to_table.clone(),
                    parent_col: fk.to_column.clone(),
                    cardinality: fk.cardinality,
                };
                adj.entry(fwd.from.clone()).or_default().push(fwd);
                adj.entry(rev.from.clone()).or_default().push(rev);
            }
        }
        for steps in adj.values_mut() {
            steps.sort();
            steps.dedup();
        }
        adj
    }

    fn suggest_closest_assets(&self, query: &str, missing: &[String], limit: usize) -> Vec<String> {
        let mut probe_tokens: BTreeSet<String> = tokenize(query).into_iter().collect();
        for m in missing {
            probe_tokens.extend(tokenize(m));
        }
        let mut scored: Vec<(f64, String)> = Vec::new();
        for metric in self.metrics.values() {
            let mut toks: BTreeSet<String> = tokenize(&metric.name).into_iter().collect();
            for s in &metric.synonyms {
                toks.extend(tokenize(s));
            }
            let overlap = jaccard(&probe_tokens, &toks);
            let status_bonus = if metric.status == CertificationStatus::Certified {
                0.05
            } else {
                0.0
            };
            scored.push((
                overlap + status_bonus,
                format!("metric:{} ({})", metric.name, metric.status.as_str()),
            ));
        }
        for term in self.terms.values() {
            let mut toks: BTreeSet<String> = tokenize(&term.name).into_iter().collect();
            for s in &term.synonyms {
                toks.extend(tokenize(s));
            }
            let overlap = jaccard(&probe_tokens, &toks);
            scored.push((
                overlap,
                format!("term:{} -> {}", term.name, term.physical_table),
            ));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().take(limit).map(|(_, s)| s).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct UndirectedFkStep {
    from: String,
    from_col: String,
    to: String,
    to_col: String,
    child_table: String,
    child_col: String,
    parent_table: String,
    parent_col: String,
    cardinality: JoinCardinality,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalUndirectedEdge {
    a_table: String,
    a_col: String,
    b_table: String,
    b_col: String,
    child_table: String,
    parent_table: String,
    cardinality: JoinCardinality,
}

impl UndirectedFkStep {
    fn canonical_key(&self) -> CanonicalUndirectedEdge {
        if (self.from.as_str(), self.from_col.as_str()) <= (self.to.as_str(), self.to_col.as_str())
        {
            CanonicalUndirectedEdge {
                a_table: self.from.clone(),
                a_col: self.from_col.clone(),
                b_table: self.to.clone(),
                b_col: self.to_col.clone(),
                child_table: self.child_table.clone(),
                parent_table: self.parent_table.clone(),
                cardinality: self.cardinality,
            }
        } else {
            CanonicalUndirectedEdge {
                a_table: self.to.clone(),
                a_col: self.to_col.clone(),
                b_table: self.from.clone(),
                b_col: self.from_col.clone(),
                child_table: self.child_table.clone(),
                parent_table: self.parent_table.clone(),
                cardinality: self.cardinality,
            }
        }
    }
}

fn orient_join_step(edge: &CanonicalUndirectedEdge, from_a_to_b: bool) -> JoinStep {
    let (left_table, left_column, right_table, right_column) = if from_a_to_b {
        (
            edge.a_table.clone(),
            edge.a_col.clone(),
            edge.b_table.clone(),
            edge.b_col.clone(),
        )
    } else {
        (
            edge.b_table.clone(),
            edge.b_col.clone(),
            edge.a_table.clone(),
            edge.a_col.clone(),
        )
    };
    let (direction, fans_out) = match edge.cardinality {
        JoinCardinality::OneToOne => ("one_to_one".to_string(), false),
        JoinCardinality::ManyToMany => ("many_to_many".to_string(), true),
        JoinCardinality::ManyToOne => {
            if left_table == edge.child_table && right_table == edge.parent_table {
                ("many_to_one".to_string(), false)
            } else {
                ("one_to_many".to_string(), true)
            }
        }
    };
    JoinStep {
        left_table,
        left_column,
        right_table,
        right_column,
        direction,
        fans_out,
    }
}

fn pick_root_table(plan_tables: &BTreeSet<String>, edges: &[CanonicalUndirectedEdge]) -> String {
    // Prefer a table that sits at the finest grain (acts as child in ManyToOne edges, never parent),
    // breaking ties by highest outgoing ManyToOne count, then lexicographically.
    let mut best: Option<(i32, String)> = None;
    for tbl in plan_tables {
        let mut child_cnt = 0_i32;
        let mut parent_cnt = 0_i32;
        for e in edges {
            if e.cardinality == JoinCardinality::ManyToOne {
                if &e.child_table == tbl {
                    child_cnt += 1;
                }
                if &e.parent_table == tbl {
                    parent_cnt += 1;
                }
            }
        }
        let score = child_cnt * 10 - parent_cnt * 15;
        let replace = match &best {
            None => true,
            Some((bs, bt)) => score > *bs || (score == *bs && tbl < bt),
        };
        if replace {
            best = Some((score, tbl.clone()));
        }
    }
    best.map_or_else(String::new, |(_, t)| t)
}

/// Deterministic BFS returning the lexicographically first shortest path and count of distinct
/// equal-length shortest paths (capped at 8 for bounded runtime).
fn bfs_shortest_fk_path(
    adj: &BTreeMap<String, Vec<UndirectedFkStep>>,
    start: &str,
    goal: &str,
) -> (Option<Vec<UndirectedFkStep>>, usize) {
    if start == goal {
        return (Some(Vec::new()), 1);
    }
    let mut dist: BTreeMap<String, usize> = BTreeMap::new();
    let mut queue: VecDeque<Vec<UndirectedFkStep>> = VecDeque::new();
    dist.insert(start.to_string(), 0);

    if let Some(steps) = adj.get(start) {
        for s in steps {
            queue.push_back(vec![s.clone()]);
        }
    }

    let mut best_len: Option<usize> = None;
    let mut first_path: Option<Vec<UndirectedFkStep>> = None;
    let mut alt_count = 0_usize;

    while let Some(path) = queue.pop_front() {
        let plen = path.len();
        if let Some(bl) = best_len
            && plen > bl
        {
            break;
        }
        let curr = &path[plen - 1].to;
        if curr == goal {
            if best_len.is_none() {
                best_len = Some(plen);
                first_path = Some(path);
            }
            alt_count += 1;
            if alt_count >= 8 {
                break;
            }
            continue;
        }
        if let Some(&seen_d) = dist.get(curr)
            && plen > seen_d
        {
            continue;
        }
        dist.insert(curr.clone(), plen);
        if plen >= 10 {
            continue;
        }
        if let Some(nexts) = adj.get(curr) {
            for ns in nexts {
                if ns.to == start || path.iter().any(|p| p.to == ns.to) {
                    continue;
                }
                let mut next_path = path.clone();
                next_path.push(ns.clone());
                queue.push_back(next_path);
            }
        }
    }

    (first_path, alt_count)
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            let root = self.find(self.parent[x]);
            self.parent[x] = root;
        }
        self.parent[x]
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            false
        } else {
            self.parent[rb] = ra;
            true
        }
    }
}

fn parse_columns_from_node_body(body: &str) -> Vec<ColumnMeta> {
    let mut cols = Vec::new();
    let mut in_cols = false;
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("## Columns") {
            in_cols = true;
            continue;
        }
        if t.starts_with("## ") {
            in_cols = false;
            continue;
        }
        if in_cols
            && let Some(rest) = t.strip_prefix("- `")
            && let Some((name, after)) = rest.split_once('`')
        {
            let parts: Vec<&str> = after.split_whitespace().collect();
            let col_type = parts.first().copied().unwrap_or("TEXT").to_string();
            let is_primary_key = parts.iter().any(|p| p.eq_ignore_ascii_case("PK"));
            cols.push(ColumnMeta {
                name: canonical_ident(name),
                col_type,
                is_primary_key,
                description: String::new(),
            });
        }
    }
    cols
}

fn canonical_ident(raw: &str) -> String {
    raw.trim()
        .trim_matches(['"', '`', '[', ']'])
        .to_ascii_lowercase()
}

fn canonical_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut last_us = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
    }
    out.trim_matches('_').to_string()
}

fn humanize_ident(ident: &str) -> String {
    ident
        .split('_')
        .filter(|s| !s.is_empty())
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn normalize_phrase(s: &str) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn metric_matches_phrase(metric: &CertifiedMetric, query_norm: &str) -> bool {
    let id_space = metric.id.replace('_', " ");
    let name_norm = normalize_phrase(&metric.name);
    if (!name_norm.is_empty() && query_norm.contains(&name_norm))
        || (!id_space.is_empty() && query_norm.contains(&id_space))
    {
        return true;
    }
    metric.synonyms.iter().any(|syn| {
        let sn = normalize_phrase(syn);
        !sn.is_empty() && contains_word_boundary(query_norm, &sn)
    })
}

fn metric_matches_concept(metric: &CertifiedMetric, concept_norm: &str) -> bool {
    let id_space = metric.id.replace('_', " ");
    let name_norm = normalize_phrase(&metric.name);
    if concept_norm == metric.id || concept_norm == id_space || concept_norm == name_norm {
        return true;
    }
    metric
        .synonyms
        .iter()
        .any(|s| normalize_phrase(s) == concept_norm)
}

fn term_matches_phrase(term: &BusinessTerm, query_norm: &str) -> bool {
    let name_norm = normalize_phrase(&term.name);
    if !name_norm.is_empty() && contains_word_boundary(query_norm, &name_norm) {
        return true;
    }
    term.synonyms.iter().any(|syn| {
        let sn = normalize_phrase(syn);
        sn.len() >= 3 && contains_word_boundary(query_norm, &sn)
    })
}

fn term_matches_concept(term: &BusinessTerm, concept_norm: &str) -> bool {
    let id_space = term.id.replace('_', " ");
    let name_norm = normalize_phrase(&term.name);
    if concept_norm == term.id || concept_norm == id_space || concept_norm == name_norm {
        return true;
    }
    term.synonyms
        .iter()
        .any(|s| normalize_phrase(s) == concept_norm)
}

fn contains_word_boundary(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || nlen > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = pos + nlen == bytes.len() || !bytes[pos + nlen].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn extract_query_concept_probes(query: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "what",
        "is",
        "the",
        "of",
        "for",
        "by",
        "per",
        "in",
        "on",
        "to",
        "from",
        "and",
        "or",
        "show",
        "me",
        "get",
        "list",
        "compute",
        "calculate",
        "total",
        "average",
        "sum",
        "count",
        "with",
        "where",
        "how",
        "many",
        "much",
        "all",
        "our",
        "last",
        "month",
        "year",
        "quarter",
        "top",
        "group",
        "grouped",
        "break",
        "down",
        "across",
        "between",
        "over",
        "time",
    ];
    let mut out = Vec::new();
    for tok in tokenize(query) {
        if tok.len() >= 3 && !STOP.contains(&tok.as_str()) && !out.contains(&tok) {
            out.push(tok);
        }
    }
    out
}

fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    inter / union.max(1.0)
}

fn json_str_vec(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(|x| x.as_str().map(ToString::to_string))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ecommerce_sql() -> &'static str {
        "\
CREATE TABLE states (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    name TEXT NOT NULL
);
CREATE TABLE cities (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    state_id INTEGER REFERENCES states(id)
);
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL,
    city_id INTEGER REFERENCES cities(id)
);
CREATE TABLE invoices (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),
    status TEXT NOT NULL
);
CREATE TABLE invoice_lines (
    id INTEGER PRIMARY KEY,
    invoice_id INTEGER REFERENCES invoices(id),
    extended_price NUMERIC NOT NULL
);
CREATE TABLE support_tickets (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),
    severity TEXT NOT NULL
);
CREATE TABLE audit_logs (
    id INTEGER PRIMARY KEY,
    payload TEXT NOT NULL
);
"
    }

    #[test]
    fn steiner_join_planner_connects_four_tables_and_detects_fanout_and_disconnect() {
        let mut cat = SemanticCatalog::new();
        let rep = cat.ingest_sql_ddl("schema.sql", sample_ecommerce_sql());
        assert_eq!(rep.tables_registered, 7);
        assert_eq!(rep.foreign_keys_registered, 5);

        // 3-terminal Steiner join requiring intermediate `invoices` + `cities` bridge tables!
        let plan = cat.plan_join_path(&["invoice_lines", "customers", "states"]);
        assert!(plan.connected);
        assert_eq!(plan.disconnected_tables, Vec::<String>::new());
        assert_eq!(plan.tables_in_plan.len(), 5);
        assert_eq!(plan.root_table.as_deref(), Some("invoice_lines"));
        assert_eq!(plan.joins.len(), 4);
        assert!(plan.rendered_sql_joins.contains("JOIN invoices"));
        assert!(plan.rendered_sql_joins.contains("JOIN cities"));
        assert_eq!(plan.warnings, Vec::<JoinWarning>::new());

        // Chasm / fan-out trap: `invoices -> customers <- support_tickets`!
        let fanout = cat.plan_join_path(&["invoices", "support_tickets"]);
        assert!(fanout.connected);
        assert!(
            fanout.warnings.iter().any(|w| matches!(
                w,
                JoinWarning::FanOutTrap { hub_table, branches }
                if hub_table == "customers" && branches.len() == 2
            )),
            "expected FanOutTrap on customers hub, got {:?}",
            fanout.warnings
        );

        // Disconnected island table `audit_logs` fails connectivity gate!
        let disc = cat.plan_join_path(&["invoices", "audit_logs"]);
        assert!(!disc.connected);
        assert_eq!(disc.disconnected_tables, vec!["audit_logs".to_string()]);
    }

    #[test]
    fn answerability_gate_enforces_certification_coverage_and_connectivity() {
        let mut cat = SemanticCatalog::new();
        cat.ingest_sql_ddl("schema.sql", sample_ecommerce_sql());
        cat.upsert_metric(CertifiedMetric {
            id: "monthly_active_revenue".to_string(),
            name: "Monthly Active Revenue".to_string(),
            synonyms: vec!["mar".to_string(), "paid revenue".to_string()],
            description: "Total extended price of paid invoices".to_string(),
            sql_expression: "SUM(invoice_lines.extended_price)".to_string(),
            filter_clause: Some("invoices.status = 'PAID'".to_string()),
            required_tables: vec!["invoice_lines".to_string(), "invoices".to_string()],
            required_columns: vec![
                ("invoice_lines".to_string(), "extended_price".to_string()),
                ("invoices".to_string(), "status".to_string()),
            ],
            grain: "invoice_line".to_string(),
            status: CertificationStatus::Draft,
            certified_by: None,
            certified_at: None,
        });

        // Uncertified metric triggers PartiallyAnswerable when certification required.
        let draft_rep = cat.check_answerable(
            "Monthly Active Revenue by states",
            &["Monthly Active Revenue".to_string(), "states".to_string()],
            true,
        );
        assert_eq!(draft_rep.verdict, AnswerabilityVerdict::PartiallyAnswerable);
        assert_eq!(
            draft_rep.uncertified_metrics,
            vec!["monthly_active_revenue".to_string()]
        );

        // After certification -> Answerable with full 5-table join plan!
        assert!(cat.certify_metric("monthly_active_revenue", "data-lead", Timestamp(500)));
        let ok_rep = cat.check_answerable(
            "Monthly Active Revenue by states",
            &["Monthly Active Revenue".to_string(), "states".to_string()],
            true,
        );
        assert_eq!(ok_rep.verdict, AnswerabilityVerdict::Answerable);
        assert!(ok_rep.join_plan.as_ref().is_some_and(|p| p.connected));

        // Non-existent concept -> Unanswerable with helpful suggestions!
        let missing = cat.check_answerable(
            "Net Promoter Score by states",
            &["Net Promoter Score".to_string(), "states".to_string()],
            true,
        );
        assert_eq!(missing.verdict, AnswerabilityVerdict::Unanswerable);
        assert_eq!(missing.missing_concepts, vec!["Net Promoter Score"]);
        assert_ne!(missing.suggestions, Vec::<String>::new());

        // Round-trip JSON persistence!
        let rt = SemanticCatalog::from_json(&cat.to_json());
        assert_eq!(rt, cat);
    }
}
