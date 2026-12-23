//! Composable Structured `MetadataFilter` AST & Pre-Filtering Engine (`LEANN`-inspired).
//!
//! Enables arbitrary boolean predicates over any hypergraph node attribute (`kind`, `status`,
//! `ext`/`file_extension`, `path`, `project_scope`, `memory_category`, `tag`, `complexity`,
//! `belief`, `valid_from`, `okf_type`, and custom `extra_frontmatter` keys):
//! - Parsed cleanly from ergonomic CLI expressions (`ext==rs AND complexity>=5 AND NOT tag==legacy`)
//!   OR `LEANN`-style structured JSON (`{"ext": {"==": "rs"}, "complexity": {">=": 5}}`).
//! - Pre-filters retrieval inside [`crate::retrieval::RetrievalEngine`],
//!   [`crate::retrieval::LeannCsrIndex`], and [`crate::retrieval::LogicExpr::ByFilter`].
//! - Emits a deterministic 64-bit [`MetadataFilter::fingerprint`] so
//!   [`crate::retrieval::SemanticQueryCache`] never conflates results across different filters.

use std::fmt::Write as _;

use crate::error::{Result, WikiError};
use crate::io::json::JsonValue;
use crate::model::Node;

/// Typed literal value used inside [`MetadataFilter`] predicates.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterValue {
    /// Case-insensitive string literal.
    String(String),
    /// Numeric literal.
    Number(f64),
    /// Boolean literal.
    Bool(bool),
}

impl FilterValue {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::String(s) => s.trim().parse::<f64>().ok(),
            Self::Bool(_) => None,
        }
    }

    fn as_str_owned(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Number(n) => format!("{n}"),
            Self::Bool(b) => b.to_string(),
        }
    }
}

/// Composable boolean metadata predicate tree for pre-filtered retrieval.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataFilter {
    /// Field equals `value` (case-insensitive for strings; checks set membership for `tags`).
    Eq {
        /// Target field name.
        field: String,
        /// Required value.
        value: FilterValue,
    },
    /// Field does not equal `value`.
    Ne {
        /// Target field name.
        field: String,
        /// Excluded value.
        value: FilterValue,
    },
    /// Numeric field strictly greater than `value`.
    Gt {
        /// Target numeric field.
        field: String,
        /// Lower exclusive bound.
        value: f64,
    },
    /// Numeric field greater than or equal to `value`.
    Gte {
        /// Target numeric field.
        field: String,
        /// Lower inclusive bound.
        value: f64,
    },
    /// Numeric field strictly less than `value`.
    Lt {
        /// Target numeric field.
        field: String,
        /// Upper exclusive bound.
        value: f64,
    },
    /// Numeric field less than or equal to `value`.
    Lte {
        /// Target numeric field.
        field: String,
        /// Upper inclusive bound.
        value: f64,
    },
    /// Field matches any value in `values`.
    In {
        /// Target field name.
        field: String,
        /// Allowed value list.
        values: Vec<FilterValue>,
    },
    /// String field (or any tag) contains `needle` (case-insensitive).
    Contains {
        /// Target field name.
        field: String,
        /// Required substring.
        needle: String,
    },
    /// String field starts with `prefix` (case-insensitive).
    StartsWith {
        /// Target field name.
        field: String,
        /// Required prefix.
        prefix: String,
    },
    /// Field is present and non-empty on the node.
    Exists {
        /// Target field name.
        field: String,
    },
    /// Spatial predicate: node's [`crate::model::GeoLocation`] lies within `radius_km` of `(lat, lon)`.
    GeoWithinRadius {
        /// Center WGS84 latitude in degrees.
        lat: f64,
        /// Center WGS84 longitude in degrees.
        lon: f64,
        /// Inclusive radius in kilometers (Haversine great-circle distance).
        radius_km: f64,
    },
    /// Spatial predicate: node's [`crate::model::GeoLocation`] lies inside a WGS84 bounding box.
    GeoInBbox {
        /// Minimum latitude in degrees.
        min_lat: f64,
        /// Minimum longitude in degrees.
        min_lon: f64,
        /// Maximum latitude in degrees.
        max_lat: f64,
        /// Maximum longitude in degrees.
        max_lon: f64,
    },
    /// Logical conjunction of child filters (empty = `true`).
    And(Vec<Self>),
    /// Logical disjunction of child filters (empty = `false`).
    Or(Vec<Self>),
    /// Logical negation of a child filter.
    Not(Box<Self>),
}

impl MetadataFilter {
    /// Evaluates this predicate deterministically against `node`.
    #[must_use]
    pub fn matches(&self, node: &Node) -> bool {
        match self {
            Self::Eq { field, value } => eval_eq(node, field, value),
            Self::Ne { field, value } => !eval_eq(node, field, value),
            Self::Gt { field, value } => extract_number(node, field).is_some_and(|n| n > *value),
            Self::Gte { field, value } => extract_number(node, field).is_some_and(|n| n >= *value),
            Self::Lt { field, value } => extract_number(node, field).is_some_and(|n| n < *value),
            Self::Lte { field, value } => extract_number(node, field).is_some_and(|n| n <= *value),
            Self::In { field, values } => values.iter().any(|v| eval_eq(node, field, v)),
            Self::Contains { field, needle } => {
                let low = needle.to_ascii_lowercase();
                if is_tag_field(field) {
                    node.tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&low))
                } else {
                    extract_string(node, field)
                        .is_some_and(|s| s.to_ascii_lowercase().contains(&low))
                }
            }
            Self::StartsWith { field, prefix } => {
                let low = prefix.to_ascii_lowercase();
                if is_tag_field(field) {
                    node.tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().starts_with(&low))
                } else {
                    extract_string(node, field)
                        .is_some_and(|s| s.to_ascii_lowercase().starts_with(&low))
                }
            }
            Self::Exists { field } => {
                if is_tag_field(field) {
                    !node.tags.is_empty()
                } else {
                    extract_string(node, field).is_some_and(|s| !s.is_empty())
                        || extract_number(node, field).is_some()
                }
            }
            Self::GeoWithinRadius {
                lat,
                lon,
                radius_km,
            } => node
                .geo_location
                .as_ref()
                .and_then(|g| g.distance_km(*lat, *lon))
                .is_some_and(|d| d <= *radius_km),
            Self::GeoInBbox {
                min_lat,
                min_lon,
                max_lat,
                max_lon,
            } => node
                .geo_location
                .as_ref()
                .is_some_and(|g| g.in_bbox(*min_lat, *min_lon, *max_lat, *max_lon)),
            Self::And(children) => children.iter().all(|c| c.matches(node)),
            Self::Or(children) => children.iter().any(|c| c.matches(node)),
            Self::Not(inner) => !inner.matches(node),
        }
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint so caches can isolate queries by filter.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut repr = String::new();
        self.write_canonical(&mut repr);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in repr.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Parses an ergonomic CLI filter expression such as:
    /// `ext==rs AND complexity>=5 AND (tag==storage OR path^=src/io/) AND NOT status==archived`.
    pub fn parse_expr(input: &str) -> Result<Self> {
        let tokens = lex_filter_expr(input)?;
        if tokens.is_empty() {
            return Err(WikiError::Parse(
                "empty metadata filter expression".to_string(),
            ));
        }
        let mut parser = ExprParser { tokens, pos: 0 };
        let expr = parser.parse_or()?;
        if parser.pos < parser.tokens.len() {
            return Err(WikiError::Parse(format!(
                "unexpected trailing filter token `{}`",
                parser.tokens[parser.pos]
            )));
        }
        Ok(expr)
    }

    /// Parses a `LEANN`-style JSON metadata filter object, e.g.:
    /// `{"ext": {"==": "rs"}, "complexity": {">=": 5}}` or `{"and": [...], "not": {...}}`.
    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let JsonValue::Object(map) = val else {
            return Err(WikiError::Parse(
                "metadata filter JSON must be an object".to_string(),
            ));
        };
        if map.is_empty() {
            return Ok(Self::And(Vec::new()));
        }

        let mut clauses = Vec::new();
        for (key, v) in map {
            let low = key.to_ascii_lowercase();
            match low.as_str() {
                "and" => {
                    let arr = v.as_array().ok_or_else(|| {
                        WikiError::Parse("`and` filter must be a JSON array".to_string())
                    })?;
                    let mut subs = Vec::with_capacity(arr.len());
                    for item in arr {
                        subs.push(Self::from_json(item)?);
                    }
                    clauses.push(Self::And(subs));
                }
                "or" => {
                    let arr = v.as_array().ok_or_else(|| {
                        WikiError::Parse("`or` filter must be a JSON array".to_string())
                    })?;
                    let mut subs = Vec::with_capacity(arr.len());
                    for item in arr {
                        subs.push(Self::from_json(item)?);
                    }
                    clauses.push(Self::Or(subs));
                }
                "not" => {
                    clauses.push(Self::Not(Box::new(Self::from_json(v)?)));
                }
                "geo_within" | "near" => {
                    let lat = v.field("lat").and_then(JsonValue::as_f64).ok_or_else(|| {
                        WikiError::Parse("`geo_within` requires numeric `lat`".to_string())
                    })?;
                    let lon = v.field("lon").and_then(JsonValue::as_f64).ok_or_else(|| {
                        WikiError::Parse("`geo_within` requires numeric `lon`".to_string())
                    })?;
                    let radius_km = v
                        .field("radius_km")
                        .and_then(JsonValue::as_f64)
                        .ok_or_else(|| {
                            WikiError::Parse(
                                "`geo_within` requires numeric `radius_km`".to_string(),
                            )
                        })?;
                    clauses.push(Self::GeoWithinRadius {
                        lat,
                        lon,
                        radius_km: radius_km.max(0.0),
                    });
                }
                "geo_bbox" => {
                    let min_lat =
                        v.field("min_lat")
                            .and_then(JsonValue::as_f64)
                            .ok_or_else(|| {
                                WikiError::Parse("`geo_bbox` requires `min_lat`".to_string())
                            })?;
                    let min_lon =
                        v.field("min_lon")
                            .and_then(JsonValue::as_f64)
                            .ok_or_else(|| {
                                WikiError::Parse("`geo_bbox` requires `min_lon`".to_string())
                            })?;
                    let max_lat =
                        v.field("max_lat")
                            .and_then(JsonValue::as_f64)
                            .ok_or_else(|| {
                                WikiError::Parse("`geo_bbox` requires `max_lat`".to_string())
                            })?;
                    let max_lon =
                        v.field("max_lon")
                            .and_then(JsonValue::as_f64)
                            .ok_or_else(|| {
                                WikiError::Parse("`geo_bbox` requires `max_lon`".to_string())
                            })?;
                    clauses.push(Self::GeoInBbox {
                        min_lat,
                        min_lon,
                        max_lat,
                        max_lon,
                    });
                }
                _ => {
                    if let JsonValue::Object(op_map) = v {
                        for (op, op_val) in op_map {
                            clauses.push(parse_json_op(key, op, op_val)?);
                        }
                    } else if let Some(arr) = v.as_array() {
                        let vals: Vec<FilterValue> =
                            arr.iter().filter_map(json_to_filter_value).collect();
                        clauses.push(Self::In {
                            field: key.clone(),
                            values: vals,
                        });
                    } else if let Some(fv) = json_to_filter_value(v) {
                        clauses.push(Self::Eq {
                            field: key.clone(),
                            value: fv,
                        });
                    }
                }
            }
        }

        if clauses.len() == 1 {
            Ok(clauses.remove(0))
        } else {
            Ok(Self::And(clauses))
        }
    }

    fn write_canonical(&self, out: &mut String) {
        match self {
            Self::Eq { field, value } => {
                let _ = write!(
                    out,
                    "eq({},{})",
                    field.to_ascii_lowercase(),
                    value.as_str_owned()
                );
            }
            Self::Ne { field, value } => {
                let _ = write!(
                    out,
                    "ne({},{})",
                    field.to_ascii_lowercase(),
                    value.as_str_owned()
                );
            }
            Self::Gt { field, value } => {
                let _ = write!(out, "gt({},{value:.6})", field.to_ascii_lowercase());
            }
            Self::Gte { field, value } => {
                let _ = write!(out, "gte({},{value:.6})", field.to_ascii_lowercase());
            }
            Self::Lt { field, value } => {
                let _ = write!(out, "lt({},{value:.6})", field.to_ascii_lowercase());
            }
            Self::Lte { field, value } => {
                let _ = write!(out, "lte({},{value:.6})", field.to_ascii_lowercase());
            }
            Self::In { field, values } => {
                let _ = write!(out, "in({},[", field.to_ascii_lowercase());
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&v.as_str_owned());
                }
                out.push_str("])");
            }
            Self::Contains { field, needle } => {
                let _ = write!(
                    out,
                    "contains({},{})",
                    field.to_ascii_lowercase(),
                    needle.to_ascii_lowercase()
                );
            }
            Self::StartsWith { field, prefix } => {
                let _ = write!(
                    out,
                    "starts({},{})",
                    field.to_ascii_lowercase(),
                    prefix.to_ascii_lowercase()
                );
            }
            Self::Exists { field } => {
                let _ = write!(out, "exists({})", field.to_ascii_lowercase());
            }
            Self::GeoWithinRadius {
                lat,
                lon,
                radius_km,
            } => {
                let _ = write!(out, "geo_within({lat:.6},{lon:.6},{radius_km:.6})");
            }
            Self::GeoInBbox {
                min_lat,
                min_lon,
                max_lat,
                max_lon,
            } => {
                let _ = write!(
                    out,
                    "geo_bbox({min_lat:.6},{min_lon:.6},{max_lat:.6},{max_lon:.6})"
                );
            }
            Self::And(children) => {
                out.push_str("and(");
                for (i, c) in children.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    c.write_canonical(out);
                }
                out.push(')');
            }
            Self::Or(children) => {
                out.push_str("or(");
                for (i, c) in children.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    c.write_canonical(out);
                }
                out.push(')');
            }
            Self::Not(inner) => {
                out.push_str("not(");
                inner.write_canonical(out);
                out.push(')');
            }
        }
    }
}

fn is_tag_field(field: &str) -> bool {
    field.eq_ignore_ascii_case("tag") || field.eq_ignore_ascii_case("tags")
}

fn is_ext_field(field: &str) -> bool {
    field.eq_ignore_ascii_case("ext") || field.eq_ignore_ascii_case("file_extension")
}

fn normalize_ext(raw: &str) -> String {
    raw.trim().trim_start_matches('.').to_ascii_lowercase()
}

fn eval_eq(node: &Node, field: &str, value: &FilterValue) -> bool {
    if is_tag_field(field) {
        let target = value.as_str_owned().to_ascii_lowercase();
        return node.tags.iter().any(|t| t.to_ascii_lowercase() == target);
    }
    if is_ext_field(field) {
        let target = normalize_ext(&value.as_str_owned());
        return extract_extension(node).is_some_and(|e| e == target);
    }
    if field.eq_ignore_ascii_case("region") || field.eq_ignore_ascii_case("geo.region") {
        let target = value.as_str_owned();
        return node
            .geo_location
            .as_ref()
            .is_some_and(|g| g.matches_region(&target));
    }
    if let FilterValue::Bool(expected) = value {
        return extract_bool(node, field) == Some(*expected);
    }
    if let FilterValue::Number(expected) = value
        && let Some(actual) = extract_number(node, field)
    {
        return (actual - *expected).abs() < 1e-9;
    }
    let target = value.as_str_owned().to_ascii_lowercase();
    extract_string(node, field).is_some_and(|s| s.to_ascii_lowercase() == target)
}

fn extract_extension(node: &Node) -> Option<String> {
    let loc = node.source_loc.as_deref()?;
    let path_only = loc.split(':').next().unwrap_or(loc);
    let file_name = path_only.rsplit('/').next().unwrap_or(path_only);
    let (_, ext) = file_name.rsplit_once('.')?;
    let norm = ext.trim().to_ascii_lowercase();
    if norm.is_empty() { None } else { Some(norm) }
}

fn extract_string(node: &Node, field: &str) -> Option<String> {
    let low = field.trim().to_ascii_lowercase();
    match low.as_str() {
        "kind" => Some(node.kind.as_str().to_string()),
        "status" => Some(format!("{:?}", node.status).to_ascii_lowercase()),
        "title" => Some(node.title.clone()),
        "project" | "project_scope" => node.project_scope.clone(),
        "category" | "memory_category" => node.memory_category.map(|c| c.as_str().to_string()),
        "path" | "source_loc" => node.source_loc.clone(),
        "ext" | "file_extension" => extract_extension(node),
        "okf_type" => node.okf_type.clone(),
        "resource_uri" => node.resource_uri.clone(),
        "modality" => Some(
            node.extra_frontmatter
                .get("modality")
                .cloned()
                .unwrap_or_else(|| "text".to_string()),
        ),
        "region" | "geo.region" => node.geo_location.as_ref().and_then(|g| g.region.clone()),
        "zone" | "geo.zone" => node.geo_location.as_ref().and_then(|g| g.zone.clone()),
        _ => {
            let meta_key = low.strip_prefix("meta.").unwrap_or(field.trim());
            node.extra_frontmatter
                .get(meta_key)
                .or_else(|| {
                    node.extra_frontmatter
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(meta_key))
                        .map(|(_, v)| v)
                })
                .cloned()
        }
    }
}

fn extract_number(node: &Node, field: &str) -> Option<f64> {
    let low = field.trim().to_ascii_lowercase();
    match low.as_str() {
        "complexity" => Some(f64::from(node.complexity)),
        "belief" => Some(node.opinion.belief),
        "projected_belief" | "trust" => Some(node.opinion.projected_probability()),
        "tokens" | "l2_tokens" => Some(node.content.tokens_l2 as f64),
        "valid_from" => Some(node.temporal.valid_from.raw() as f64),
        "tx_from" => Some(node.temporal.tx_from.raw() as f64),
        "lat" | "geo.lat" => node.geo_location.as_ref().and_then(|g| g.lat),
        "lon" | "geo.lon" => node.geo_location.as_ref().and_then(|g| g.lon),
        _ => extract_string(node, field).and_then(|s| s.trim().parse::<f64>().ok()),
    }
}

fn extract_bool(node: &Node, field: &str) -> Option<bool> {
    let low = field.trim().to_ascii_lowercase();
    match low.as_str() {
        "has_source_loc" => Some(node.source_loc.is_some()),
        "has_claim" => Some(node.claim_key.is_some()),
        _ => {
            extract_string(node, field).and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Some(true),
                "false" | "0" | "no" => Some(false),
                _ => None,
            })
        }
    }
}

fn json_to_filter_value(v: &JsonValue) -> Option<FilterValue> {
    match v {
        JsonValue::String(s) => Some(FilterValue::String(s.clone())),
        JsonValue::Number(n) => Some(FilterValue::Number(*n)),
        JsonValue::Bool(b) => Some(FilterValue::Bool(*b)),
        _ => None,
    }
}

fn parse_json_op(field: &str, op: &str, val: &JsonValue) -> Result<MetadataFilter> {
    let op_norm = op.trim().to_ascii_lowercase();
    match op_norm.as_str() {
        "==" | "eq" => {
            let fv = json_to_filter_value(val)
                .ok_or_else(|| WikiError::Parse(format!("invalid value for `{field} ==`")))?;
            Ok(MetadataFilter::Eq {
                field: field.to_string(),
                value: fv,
            })
        }
        "!=" | "ne" => {
            let fv = json_to_filter_value(val)
                .ok_or_else(|| WikiError::Parse(format!("invalid value for `{field} !=`")))?;
            Ok(MetadataFilter::Ne {
                field: field.to_string(),
                value: fv,
            })
        }
        ">" | "gt" => {
            let n = json_to_filter_value(val)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    WikiError::Parse(format!("numeric value required for `{field} >`"))
                })?;
            Ok(MetadataFilter::Gt {
                field: field.to_string(),
                value: n,
            })
        }
        ">=" | "gte" => {
            let n = json_to_filter_value(val)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    WikiError::Parse(format!("numeric value required for `{field} >=`"))
                })?;
            Ok(MetadataFilter::Gte {
                field: field.to_string(),
                value: n,
            })
        }
        "<" | "lt" => {
            let n = json_to_filter_value(val)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    WikiError::Parse(format!("numeric value required for `{field} <`"))
                })?;
            Ok(MetadataFilter::Lt {
                field: field.to_string(),
                value: n,
            })
        }
        "<=" | "lte" => {
            let n = json_to_filter_value(val)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    WikiError::Parse(format!("numeric value required for `{field} <=`"))
                })?;
            Ok(MetadataFilter::Lte {
                field: field.to_string(),
                value: n,
            })
        }
        "in" => {
            let arr = val
                .as_array()
                .ok_or_else(|| WikiError::Parse(format!("array required for `{field} in`")))?;
            let values: Vec<FilterValue> = arr.iter().filter_map(json_to_filter_value).collect();
            Ok(MetadataFilter::In {
                field: field.to_string(),
                values,
            })
        }
        "contains" | "~=" => {
            let s = val.as_str().ok_or_else(|| {
                WikiError::Parse(format!("string required for `{field} contains`"))
            })?;
            Ok(MetadataFilter::Contains {
                field: field.to_string(),
                needle: s.to_string(),
            })
        }
        "starts_with" | "startswith" | "^=" => {
            let s = val.as_str().ok_or_else(|| {
                WikiError::Parse(format!("string required for `{field} starts_with`"))
            })?;
            Ok(MetadataFilter::StartsWith {
                field: field.to_string(),
                prefix: s.to_string(),
            })
        }
        "exists" => {
            let want = val.as_bool().unwrap_or(true);
            let inner = MetadataFilter::Exists {
                field: field.to_string(),
            };
            Ok(if want {
                inner
            } else {
                MetadataFilter::Not(Box::new(inner))
            })
        }
        _ => Err(WikiError::Parse(format!(
            "unsupported filter operator `{op}` on `{field}`"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Recursive-descent CLI expression parser (`AND`, `OR`, `NOT`, `(...)`, ops)
// ---------------------------------------------------------------------------

fn lex_filter_expr(input: &str) -> Result<Vec<String>> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0_usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '(' || ch == ')' || ch == '[' || ch == ']' || ch == ',' {
            tokens.push(ch.to_string());
            i += 1;
            continue;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    buf.push(chars[i + 1]);
                    i += 2;
                } else if chars[i] == quote {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    buf.push(chars[i]);
                    i += 1;
                }
            }
            if !closed {
                return Err(WikiError::Parse(
                    "unclosed quoted string in filter".to_string(),
                ));
            }
            tokens.push(format!("\"{buf}\""));
            continue;
        }
        // Two-character operators: ==, !=, >=, <=, ~=, ^=
        if i + 1 < chars.len() {
            let pair = (chars[i], chars[i + 1]);
            if matches!(pair, ('=' | '!' | '>' | '<' | '~' | '^', '=')) {
                tokens.push(format!("{}{}", pair.0, pair.1));
                i += 2;
                continue;
            }
        }
        if ch == '>' || ch == '<' || ch == '=' {
            tokens.push(if ch == '=' {
                "==".to_string()
            } else {
                ch.to_string()
            });
            i += 1;
            continue;
        }
        // Bare identifier / value token
        let start = i;
        while i < chars.len()
            && !chars[i].is_whitespace()
            && !matches!(
                chars[i],
                '(' | ')' | '[' | ']' | ',' | '=' | '!' | '>' | '<' | '~' | '^'
            )
        {
            i += 1;
        }
        let word: String = chars[start..i].iter().collect();
        if !word.is_empty() {
            tokens.push(word);
        }
    }
    Ok(tokens)
}

struct ExprParser {
    tokens: Vec<String>,
    pos: usize,
}

impl ExprParser {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn next(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_or(&mut self) -> Result<MetadataFilter> {
        let mut items = vec![self.parse_and()?];
        while self
            .peek()
            .is_some_and(|t| t.eq_ignore_ascii_case("OR") || t == "||")
        {
            self.pos += 1;
            items.push(self.parse_and()?);
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            Ok(MetadataFilter::Or(items))
        }
    }

    fn parse_and(&mut self) -> Result<MetadataFilter> {
        let mut items = vec![self.parse_unary()?];
        while self
            .peek()
            .is_some_and(|t| t.eq_ignore_ascii_case("AND") || t == "&&")
        {
            self.pos += 1;
            items.push(self.parse_unary()?);
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            Ok(MetadataFilter::And(items))
        }
    }

    fn parse_unary(&mut self) -> Result<MetadataFilter> {
        if self
            .peek()
            .is_some_and(|t| t.eq_ignore_ascii_case("NOT") || t == "!")
        {
            self.pos += 1;
            return Ok(MetadataFilter::Not(Box::new(self.parse_unary()?)));
        }
        if self.peek() == Some("(") {
            self.pos += 1;
            let inner = self.parse_or()?;
            if self.peek() != Some(")") {
                return Err(WikiError::Parse(
                    "missing closing `)` in filter".to_string(),
                ));
            }
            self.pos += 1;
            return Ok(inner);
        }
        self.parse_predicate()
    }

    fn parse_predicate(&mut self) -> Result<MetadataFilter> {
        let first = self
            .next()
            .ok_or_else(|| WikiError::Parse("expected filter field name".to_string()))?;
        if first.eq_ignore_ascii_case("EXISTS") {
            let field = self
                .next()
                .ok_or_else(|| WikiError::Parse("expected field name after EXISTS".to_string()))?;
            return Ok(MetadataFilter::Exists {
                field: unquote(&field),
            });
        }
        if (first.eq_ignore_ascii_case("geo_within") || first.eq_ignore_ascii_case("near"))
            && self.peek() == Some("(")
        {
            let nums = self.parse_number_tuple(3, &first)?;
            return Ok(MetadataFilter::GeoWithinRadius {
                lat: nums[0],
                lon: nums[1],
                radius_km: nums[2].max(0.0),
            });
        }
        if first.eq_ignore_ascii_case("geo_bbox") && self.peek() == Some("(") {
            let nums = self.parse_number_tuple(4, &first)?;
            return Ok(MetadataFilter::GeoInBbox {
                min_lat: nums[0],
                min_lon: nums[1],
                max_lat: nums[2],
                max_lon: nums[3],
            });
        }
        let field = unquote(&first);
        let op = self
            .next()
            .ok_or_else(|| WikiError::Parse(format!("expected operator after `{field}`")))?;
        let op_low = op.to_ascii_lowercase();

        if op_low == "in" {
            let values = self.parse_value_list()?;
            return Ok(MetadataFilter::In { field, values });
        }

        let raw_val = self
            .next()
            .ok_or_else(|| WikiError::Parse(format!("expected value after `{field} {op}`")))?;
        let val = parse_literal(&raw_val);

        match op_low.as_str() {
            "==" | "eq" => Ok(MetadataFilter::Eq { field, value: val }),
            "!=" | "ne" => Ok(MetadataFilter::Ne { field, value: val }),
            ">" | "gt" => Ok(MetadataFilter::Gt {
                field,
                value: val
                    .as_f64()
                    .ok_or_else(|| WikiError::Parse(format!("expected number after `{op}`")))?,
            }),
            ">=" | "gte" => Ok(MetadataFilter::Gte {
                field,
                value: val
                    .as_f64()
                    .ok_or_else(|| WikiError::Parse(format!("expected number after `{op}`")))?,
            }),
            "<" | "lt" => Ok(MetadataFilter::Lt {
                field,
                value: val
                    .as_f64()
                    .ok_or_else(|| WikiError::Parse(format!("expected number after `{op}`")))?,
            }),
            "<=" | "lte" => Ok(MetadataFilter::Lte {
                field,
                value: val
                    .as_f64()
                    .ok_or_else(|| WikiError::Parse(format!("expected number after `{op}`")))?,
            }),
            "~=" | "contains" => Ok(MetadataFilter::Contains {
                field,
                needle: val.as_str_owned(),
            }),
            "^=" | "startswith" | "starts_with" => Ok(MetadataFilter::StartsWith {
                field,
                prefix: val.as_str_owned(),
            }),
            _ => Err(WikiError::Parse(format!("unknown filter operator `{op}`"))),
        }
    }

    fn parse_number_tuple(&mut self, expected: usize, fn_name: &str) -> Result<Vec<f64>> {
        if self.peek() != Some("(") {
            return Err(WikiError::Parse(format!("expected `(` after `{fn_name}`")));
        }
        self.pos += 1;
        let mut nums = Vec::with_capacity(expected);
        while let Some(tok) = self.peek() {
            if tok == ")" {
                self.pos += 1;
                break;
            }
            if tok == "," {
                self.pos += 1;
                continue;
            }
            let item = self.next().unwrap_or_default();
            let val = item.parse::<f64>().map_err(|_| {
                WikiError::Parse(format!(
                    "numeric argument expected in `{fn_name}(...)`, got `{item}`"
                ))
            })?;
            nums.push(val);
        }
        if nums.len() != expected {
            return Err(WikiError::Parse(format!(
                "`{fn_name}` expects {expected} numeric arguments, got {}",
                nums.len()
            )));
        }
        Ok(nums)
    }

    fn parse_value_list(&mut self) -> Result<Vec<FilterValue>> {
        if self.peek() != Some("[") {
            return Err(WikiError::Parse("expected `[` after `IN`".to_string()));
        }
        self.pos += 1;
        let mut out = Vec::new();
        while let Some(tok) = self.peek() {
            if tok == "]" {
                self.pos += 1;
                return Ok(out);
            }
            if tok == "," {
                self.pos += 1;
                continue;
            }
            let item = self.next().unwrap_or_default();
            out.push(parse_literal(&item));
        }
        Err(WikiError::Parse(
            "unclosed `[` list in `IN` filter".to_string(),
        ))
    }
}

fn unquote(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        raw[1..raw.len() - 1].to_string()
    } else {
        raw.to_string()
    }
}

fn parse_literal(raw: &str) -> FilterValue {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return FilterValue::String(raw[1..raw.len() - 1].to_string());
    }
    if raw.eq_ignore_ascii_case("true") {
        return FilterValue::Bool(true);
    }
    if raw.eq_ignore_ascii_case("false") {
        return FilterValue::Bool(false);
    }
    if let Ok(num) = raw.parse::<f64>() {
        return FilterValue::Number(num);
    }
    FilterValue::String(raw.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::HypergraphStore;
    use crate::model::{NodeDraft, NodeKind, SourceTrust, Timestamp};

    #[test]
    fn parses_cli_and_json_metadata_filters_and_matches_node_attributes() {
        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        let rs_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                "LeannCsrIndex",
                "Zero-vector CSR proximity index",
                now,
            )
            .with_source_loc("src/retrieval/leann.rs:42")
            .with_complexity(14)
            .with_tags(["retrieval", "csr"])
            .with_extra_frontmatter(std::collections::BTreeMap::from([(
                "owner".to_string(),
                "core-ir".to_string(),
            )]))
            .with_trust(SourceTrust::HumanSpec, 0.95),
        );
        let py_id = store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                "BenchHelper",
                "Python benchmark runner",
                now,
            )
            .with_source_loc("benchmarks/run.py:10")
            .with_complexity(3)
            .with_tags(["bench"])
            .with_trust(SourceTrust::AgentObserved, 0.70),
        );

        let rs_node = store.node(rs_id).unwrap();
        let py_node = store.node(py_id).unwrap();

        let cli_filter = MetadataFilter::parse_expr(
            "ext==.rs AND complexity>=10 AND path^=src/retrieval/ AND owner==core-ir AND NOT tag==bench",
        )
        .expect("parse cli expr");
        assert!(cli_filter.matches(rs_node));
        assert!(!cli_filter.matches(py_node));

        let in_filter =
            MetadataFilter::parse_expr("ext IN [rs, py] AND (complexity>10 OR tag==bench)")
                .expect("parse in expr");
        assert!(in_filter.matches(rs_node));
        assert!(in_filter.matches(py_node));

        let json_raw =
            r#"{"ext": {"==": "rs"}, "complexity": {">=": 10}, "owner": {"==": "core-ir"}}"#;
        let json_val = JsonValue::parse(json_raw).expect("json");
        let json_filter = MetadataFilter::from_json(&json_val).expect("parse json filter");
        assert!(json_filter.matches(rs_node));
        assert!(!json_filter.matches(py_node));
        assert_ne!(cli_filter.fingerprint(), in_filter.fingerprint());
    }
}
