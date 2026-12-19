//! Five-stage cognitive-spectral hybrid retrieval, iterative `DeepResearch`, `wiki://` VFS
//! recursive retrieval, intent auto-routing, and submodular context packing.

pub mod auto_router;
pub mod cognitive;
pub mod compressor;
pub mod deep_research;
pub mod hypergraph_ppr;
pub mod lexical;
pub mod packer;
pub mod semantic;
pub mod session_search;
pub mod tokenizer;
pub mod vfs;

pub use auto_router::{
    AutoAskReport, IntentClassification, SearchIntent, auto_ask, classify_query_intent,
};
pub use cognitive::{QueryRequest, RetrievalEngine, RetrievalResult, RetrievalWeights, ScoredNode};
pub use compressor::{
    CcrCache, CompressConfig, CompressedOutput, CompressionStats, ContentType, detect_content_type,
};
pub use deep_research::{DeepResearchConfig, DeepResearchDossier, run_deep_research};
pub use lexical::{Embedder, LexicalIndex, NoopEmbedder};
pub use packer::{ContextPacket, PackedEntry, PackerConfig, pack_context, pack_context_for_agent};
pub use semantic::{LocalSemanticIndex, SEMANTIC_DIM};
pub use session_search::{
    SessionHit, SessionIndex, SessionSearchConfig, render_session_hits_markdown, search_sessions,
};
pub use vfs::{
    RetrievalTrajectory, TrajectoryStep, VfsEntry, VfsEntryKind, VfsGrepHit, VfsIndex,
    VfsSearchConfig, VfsSearchHit, VfsSearchResult, block_vfs_uri, node_vfs_uri, normalize_vfs_uri,
    vfs_cat, vfs_grep, vfs_ls, vfs_recursive_search, vfs_tree,
};
