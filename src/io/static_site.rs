//! Zero-Server Static HTML Wiki Site Exporter (inspired by `CodeWiki --github-pages`).
//!
//! Emits a self-contained static site (`index.html` + `search_index.json`) ready to host on
//! GitHub Pages or open directly via `file://` with zero backend server, featuring:
//! - Client-side instant search across all nodes, code symbols, boundaries, skills, and workflows
//! - C4 Architecture (`C4` subgraph diagram), Runtime Call `sequenceDiagram`, and SQL `erDiagram`
//! - Interactive Subsystem Module Tree sidebar and 7-check Structural Lint dashboard

use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::evolve::{LintConfig, run_structural_lint};
use crate::graph::{DEFAULT_COMPLEXITY_THRESHOLD, HypergraphStore, analyze_topology};
use crate::io::json::JsonValue;
use crate::io::mermaid::{
    render_c4_architecture_mermaid, render_er_mermaid, render_sequence_mermaid,
};
use crate::model::{NodeKind, NodeStatus, ResolutionTier, Timestamp};

/// Summary returned by [`export_static_site`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StaticSiteReport {
    /// Number of active entries indexed for client-side search.
    pub entries_indexed: usize,
    /// Total byte size of generated `index.html`.
    pub html_bytes: usize,
    /// Number of subsystems represented in the sidebar tree.
    pub subsystems: usize,
}

/// Exports a self-contained GitHub-Pages-ready static HTML + JSON wiki bundle into `out_dir`.
pub fn export_static_site(
    store: &HypergraphStore,
    out_dir: impl AsRef<Path>,
    now: Timestamp,
) -> Result<StaticSiteReport> {
    let root = out_dir.as_ref();
    fs::create_dir_all(root)?;

    let topo = analyze_topology(store, DEFAULT_COMPLEXITY_THRESHOLD);
    let lint = run_structural_lint(store, now, LintConfig::default());
    let c4_mermaid = render_c4_architecture_mermaid(store, 12);
    let seq_mermaid = render_sequence_mermaid(store, 18);
    let has_sql = store
        .nodes()
        .any(|n| n.status == NodeStatus::Active && n.tags.iter().any(|t| t == "sql-table"));
    let er_mermaid = if has_sql {
        render_er_mermaid(store)
    } else {
        String::new()
    };

    let mut search_rows = Vec::new();
    for node in store.nodes() {
        if node.status != NodeStatus::Active || node.kind == NodeKind::Episode {
            continue;
        }
        search_rows.push(JsonValue::object(vec![
            ("id", JsonValue::String(node.id.to_string())),
            ("kind", JsonValue::String(node.kind.as_str().to_string())),
            ("title", JsonValue::String(node.title.clone())),
            ("digest", JsonValue::String(node.content.digest.clone())),
            (
                "body",
                JsonValue::String(node.content.text(ResolutionTier::L2).to_string()),
            ),
            (
                "tags",
                JsonValue::Array(node.tags.iter().cloned().map(JsonValue::String).collect()),
            ),
            (
                "loc",
                node.source_loc
                    .as_ref()
                    .map_or(JsonValue::Null, |l| JsonValue::String(l.clone())),
            ),
            (
                "links",
                JsonValue::Number(store.incident_edges(node.id).len() as f64),
            ),
        ]));
    }

    let sub_rows: Vec<JsonValue> = topo
        .subsystems
        .iter()
        .map(|(name, ids)| {
            JsonValue::object(vec![
                ("name", JsonValue::String(name.clone())),
                (
                    "modules",
                    JsonValue::Array(
                        ids.iter()
                            .filter_map(|&id| store.node(id))
                            .map(|n| JsonValue::String(n.title.clone()))
                            .collect(),
                    ),
                ),
            ])
        })
        .collect();

    let payload = JsonValue::object(vec![
        ("nodes_count", JsonValue::Number(store.node_count() as f64)),
        ("edges_count", JsonValue::Number(store.edge_count() as f64)),
        (
            "health_pct",
            JsonValue::Number((lint.health_score() * 100.0).round()),
        ),
        ("lint_md", JsonValue::String(lint.to_markdown(store))),
        ("log_md", JsonValue::String(store.render_log_md())),
        ("c4_mermaid", JsonValue::String(c4_mermaid)),
        ("seq_mermaid", JsonValue::String(seq_mermaid)),
        ("er_mermaid", JsonValue::String(er_mermaid)),
        ("subsystems", JsonValue::Array(sub_rows)),
        ("entries", JsonValue::Array(search_rows)),
    ]);

    let json_text = payload.to_json_string();
    fs::write(root.join("search_index.json"), &json_text)?;

    // Safely escape `</` inside inline `<script>` JSON so untrusted source code can never break HTML!
    let safe_inline_json = json_text.replace("</", "<\\/");
    let html = render_static_html(&safe_inline_json);
    let html_bytes = html.len();
    fs::write(root.join("index.html"), html)?;

    Ok(StaticSiteReport {
        entries_indexed: payload
            .field("entries")
            .and_then(JsonValue::as_array)
            .map_or(0, <[JsonValue]>::len),
        html_bytes,
        subsystems: topo.subsystems.len(),
    })
}

fn render_static_html(inline_json: &str) -> String {
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>agent_wiki_rs — Static Code &amp; Knowledge Atlas</title>
<style>
  :root {{ --bg:#0d1117; --side:#11161d; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); display:flex; min-height:100vh; }}
  aside {{ width:270px; background:var(--side); border-right:1px solid var(--border); padding:18px; position:sticky; top:0; height:100vh; overflow:auto; }}
  main {{ flex:1; padding:24px 32px; max-width:1080px; }}
  h1,h2,h3 {{ margin-top:0; }}
  .nav-btn {{ display:block; width:100%; text-align:left; background:transparent; border:1px solid transparent; color:var(--fg); padding:8px 10px; border-radius:6px; cursor:pointer; margin-bottom:4px; font-size:14px; }}
  .nav-btn:hover, .nav-btn.active {{ background:var(--card); border-color:var(--border); color:var(--accent); }}
  input {{ width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:var(--bg); color:var(--fg); margin-bottom:14px; font-size:14px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; }}
  .item {{ padding:12px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px; cursor:pointer; background:#0f141b; }}
  .item:hover {{ border-color:var(--accent); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:#21262d; border:1px solid var(--border); text-transform:uppercase; margin-right:6px; }}
  pre {{ background:#090d12; border:1px solid var(--border); border-radius:8px; padding:14px; overflow:auto; white-space:pre-wrap; font-size:13px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
</style>
</head>
<body>
<aside>
  <h2>agent_wiki_rs</h2>
  <p id="meta" class="muted"></p>
  <button class="nav-btn active" onclick="showTab('search')">Search &amp; Explorer</button>
  <button class="nav-btn" onclick="showTab('c4')">C4 Architecture</button>
  <button class="nav-btn" onclick="showTab('seq')">Call Sequence</button>
  <button class="nav-btn" onclick="showTab('er')">Database ER</button>
  <button class="nav-btn" onclick="showTab('lint')">Structural Lint</button>
  <button class="nav-btn" onclick="showTab('log')">Operation Log</button>
  <hr style="border-color:var(--border);margin:14px 0" />
  <div class="muted" style="margin-bottom:8px">SUBSYSTEMS</div>
  <div id="subs"></div>
</aside>
<main id="view"></main>
<script id="wiki-data" type="application/json">{inline_json}</script>
<script>
const DATA = JSON.parse(document.getElementById('wiki-data').textContent);
document.getElementById('meta').textContent = DATA.nodes_count + ' nodes · ' + DATA.edges_count + ' edges · ' + DATA.health_pct + '% health';

const subsEl = document.getElementById('subs');
DATA.subsystems.forEach(s => {{
  const b = document.createElement('button');
  b.className = 'nav-btn';
  b.textContent = s.name + ' (' + s.modules.length + ')';
  b.onclick = () => showSearch(s.name);
  subsEl.appendChild(b);
}});

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function showTab(tab) {{
  const v = document.getElementById('view');
  if (tab === 'search') return showSearch('');
  if (tab === 'c4') {{
    v.innerHTML = '<div class="panel"><h2>C4 Layered Architecture</h2><pre class="mermaid">' + esc(DATA.c4_mermaid) + '</pre></div>';
  }} else if (tab === 'seq') {{
    v.innerHTML = '<div class="panel"><h2>Cross-Module Call Sequence</h2><pre class="mermaid">' + esc(DATA.seq_mermaid) + '</pre></div>';
  }} else if (tab === 'er') {{
    v.innerHTML = '<div class="panel"><h2>Database Entity-Relationship Schema</h2><pre class="mermaid">' + esc(DATA.er_mermaid || 'erDiagram\n    NO_SQL_SCHEMA {{\n        string status\n    }}') + '</pre></div>';
  }} else if (tab === 'lint') {{
    v.innerHTML = '<div class="panel"><h2>Structural Lint Report</h2><pre>' + esc(DATA.lint_md) + '</pre></div>';
  }} else if (tab === 'log') {{
    v.innerHTML = '<div class="panel"><h2>Operation Log (log.md)</h2><pre>' + esc(DATA.log_md) + '</pre></div>';
  }}
  renderMermaid();
}}

function showSearch(initial) {{
  const v = document.getElementById('view');
  v.innerHTML = '<div class="panel"><h2>Knowledge, Symbol &amp; Boundary Explorer</h2><input id="q" type="text" placeholder="Filter modules, symbols, boundaries, skills, facts..." value="' + esc(initial) + '" /><div id="res"></div></div>';
  const qEl = document.getElementById('q');
  const draw = () => {{
    const terms = qEl.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    const matches = DATA.entries.filter(e => {{
      if (!terms.length) return true;
      const hay = (e.title + ' ' + e.digest + ' ' + (e.loc || '') + ' ' + e.tags.join(' ')).toLowerCase();
      return terms.every(t => hay.includes(t));
    }}).slice(0, 80);
    document.getElementById('res').innerHTML = matches.map((e, idx) =>
      '<div class="item" onclick="showEntry(\'' + esc(e.id) + '\')"><span class="pill">' + esc(e.kind) + '</span><strong>' + esc(e.title) + '</strong>' + (e.loc ? ' <code>' + esc(e.loc) + '</code>' : '') + '<div class="muted">' + esc(e.digest) + '</div></div>'
    ).join('') || '<p class="muted">No matching entries.</p>';
  }};
  qEl.oninput = draw;
  draw();
}}

function showEntry(id) {{
  const e = DATA.entries.find(x => x.id === id);
  if (!e) return;
  document.getElementById('view').innerHTML = '<div class="panel"><button class="nav-btn" onclick="showSearch(\'\')">&larr; Back</button><h2><span class="pill">' + esc(e.kind) + '</span> ' + esc(e.title) + '</h2><p class="muted">ID: ' + esc(e.id) + (e.loc ? ' · Source: ' + esc(e.loc) : '') + ' · Links: ' + e.links + '</p><pre>' + esc(e.body) + '</pre></div>';
}}

function renderMermaid() {{
  if (window.mermaid) {{
    window.mermaid.run({{ querySelector: '.mermaid' }});
  }}
}}

showSearch('');
</script>
<script type="module">
  import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
  mermaid.initialize({{ startOnLoad: false, theme: 'dark' }});
  window.mermaid = mermaid;
</script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{NodeDraft, SourceTrust};

    #[test]
    fn exports_self_contained_static_html_site_and_search_index() {
        let dir = std::env::temp_dir().join(format!(
            "agent_wiki_rs_static_site_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let mut store = HypergraphStore::new();
        let now = Timestamp(100);
        store.insert_raw_node(
            NodeDraft::new(
                NodeKind::Entity,
                "Module core::router",
                "Routes HTTP requests safely even with </script> text.",
                now,
            )
            .with_tags(["rust", "code"])
            .with_trust(SourceTrust::VerifiedTest, 0.96)
            .with_source_loc("src/core/router.rs:1"),
        );

        let rep = export_static_site(&store, &dir, now).expect("static site");
        assert_eq!(rep.entries_indexed, 1);
        assert!(dir.join("index.html").exists());
        assert!(dir.join("search_index.json").exists());

        let html = fs::read_to_string(dir.join("index.html")).expect("read html");
        assert!(html.contains("Module core::router"));
        // Verify raw `</script>` inside payload was safely escaped as `<\/script>`.
        assert!(html.contains(r"<\/script>"));

        let _ = fs::remove_dir_all(&dir);
    }
}
