//! Five-stage cognitive-spectral hybrid retrieval, iterative `DeepResearch`, and submodular context packing.

pub mod cognitive;
pub mod compressor;
pub mod deep_research;
pub mod hypergraph_ppr;
pub mod lexical;
pub mod packer;
pub mod semantic;
pub mod tokenizer;

pub use cognitive::{QueryRequest, RetrievalEngine, RetrievalResult, RetrievalWeights, ScoredNode};
pub use compressor::{
    CcrCache, CompressConfig, CompressedOutput, CompressionStats, ContentType, detect_content_type,
};
pub use deep_research::{DeepResearchConfig, DeepResearchDossier, run_deep_research};
pub use lexical::{Embedder, LexicalIndex, NoopEmbedder};
pub use packer::{ContextPacket, PackedEntry, PackerConfig, pack_context};
pub use semantic::{LocalSemanticIndex, SEMANTIC_DIM};
