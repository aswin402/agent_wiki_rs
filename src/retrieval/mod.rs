//! Five-stage cognitive-spectral hybrid retrieval, iterative `DeepResearch`, `wiki://` VFS
//! recursive retrieval, intent auto-routing, and submodular context packing.

pub mod auto_router;
pub mod cognitive;
pub mod compressor;
pub mod criteria;
pub mod deep_research;
pub mod faq;
pub mod filter;
pub mod graph_rag;
pub mod hypergraph_ppr;
pub mod leann;
pub mod lexical;
pub mod logic_form;
pub mod memo;
pub mod memorilla;
pub mod memr3;
pub mod model2vec;
pub mod packer;
pub mod pageindex;
pub mod postprocess;
pub mod query_cache;
pub mod query_rewrite;
pub mod recognition;
pub mod rewoo;
pub mod semantic;
pub mod session_search;
pub mod subgraph;
pub mod timeline;
pub mod tokenizer;
pub mod turboquant;
pub mod vector_index;
pub mod vfs;
pub mod working_canvas;
pub mod xmemory;

pub use auto_router::{
    AutoAskReport, IntentClassification, PlannedQueryResult, QueryTargetScope, ScopedHit,
    SearchIntent, TypedQuery, auto_ask, classify_query_intent, plan_typed_queries,
    plan_typed_queries_for_wiki, run_planned_ask,
};
pub use cognitive::{
    QueryRequest, RetrievalEngine, RetrievalResult, RetrievalWeights, ScoredNode, SearchRecipe,
};
pub use compressor::{
    AlignContextConfig, AlignedRequestReport, CcrCache, CompressConfig, CompressedOutput,
    CompressionStats, ContentType, align_and_compress_llm_request, detect_content_type,
    stabilize_volatile_tokens,
};
pub use criteria::{
    CriterionKind, CustomCategoryRegistry, CustomCategorySpec, ProjectScopeMode, RetrievalCriteria,
    RetrievalCriterion, StructuredExportField, StructuredExportSchema, export_structured_json,
};
pub use deep_research::{DeepResearchConfig, DeepResearchDossier, run_deep_research};
pub use faq::{
    DEFAULT_FAQ_MIN_SCORE, FaqEntry, FaqHarvestReport, FaqMatch, FaqRegistry,
    harvest_faqs_from_episodes,
};
pub use filter::{FilterValue, MetadataFilter};
pub use graph_rag::{
    CovariateClaim, GraphRagConfig, GraphRagMode, GraphRagResult, decompose_compound_query,
    run_graph_rag, run_graph_rag_cached, select_graph_rag_mode,
};
pub use hypergraph_ppr::{HypergraphPprConfig, SignalEdgeWeights};
pub use leann::{
    LeannConfig, LeannCsrIndex, LeannSearchConfig, LeannSearchStats, LeannStorageStats,
};
pub use lexical::{Embedder, LexicalIndex, NoopEmbedder};
pub use logic_form::{
    LogicExpr, LogicFormResult, TraverseDir, compile_logic_form, execute_logic_form, run_rograg,
};
pub use memo::{
    InterrogationTurn, MemoDatasetExportReport, MemoInterrogateConfig, MemoInterrogationReport,
    MemoReflectionQaSample, ReflectionQaStage, export_memo_reflection_qa, memo_interrogate,
    memo_interrogate_parts,
};
pub use memorilla::{
    MEMORILLA_EMBED_DIM, MemorillaConfig, MemorillaExportReport, MemorillaSlotPacket,
    MemorillaVerificationSample, SemanticSlot, compress_to_semantic_slots,
    export_memorilla_corpus_jsonl,
};
pub use memr3::{
    AbstentionVerdict, MemR3Action, MemR3Config, MemR3Result, MemR3RoundTrace,
    assess_evidence_abstention, run_memr3, run_memr3_with_embedder,
};
pub use model2vec::{Model2VecModel, Q4_GROUP_SIZE};
pub use packer::{
    ContextPacket, PackedEntry, PackerConfig, SessionContextWindow, apply_long_context_reorder,
    pack_context, pack_context_dedup, pack_context_for_agent,
};
pub use pageindex::{
    ForestDocumentEntry, ForestHit, ForestSearchResult, PageIndexBuildStats, PageIndexConfig,
    PageIndexForest, PageIndexHit, PageIndexReasonedResult, PageIndexSearchResult, PageIndexTree,
    PageSectionNode, TocEntry, TocVerificationReport,
};
pub use postprocess::{
    AutoMergeReport, ExpandedSentenceWindow, FacetField, FacetReport, GroupBucket, ScrollCursor,
    ScrollPage, auto_merge_parent_sections, compute_facets, expand_sentence_windows, group_hits_by,
    scroll_search_page,
};
pub use query_cache::{QueryCacheScope, SemanticCacheStats, SemanticQueryCache};
pub use query_rewrite::{ConversationTurn, QueryRewriteResult, rewrite_followup_query};
pub use recognition::{
    RecognitionMemoryConfig, RecognitionMemoryReport, RecognitionSeedAudit,
    filter_seeds_with_recognition_memory, search_with_recognition_memory,
};
pub use rewoo::{
    CitationSpan, CitationVerificationReport, GhostCitation, PseudoHydeExpansion,
    RewooExecutionReport, RewooOp, RewooPlan, RewooStep, RewooStepOutput, execute_rewoo_plan,
    execute_rewoo_plan_parts, plan_rewoo_for_query, render_highlighted_source_html,
    render_mindmap_markdown, synthesize_pseudo_hyde_expansion, verify_and_align_citations,
};
pub use semantic::{LocalSemanticIndex, SEMANTIC_DIM};
pub use session_search::{
    SessionHit, SessionIndex, SessionSearchConfig, render_session_hits_markdown, search_sessions,
};
pub use subgraph::{
    RelationalPath, SubgraphConfig, SubgraphExtraction, TypedEdgeHop, extract_pcst_and_paths,
};
pub use timeline::{
    BatchHydrationReport, HydratedNode, TimelineEntry, TimelineWindow, build_timeline,
    hydrate_nodes,
};
pub use turboquant::{
    TurboBitWidth, TurboQuantConfig, TurboQuantIndex, TurboQuantStats, TurboSyncReport,
};
pub use vector_index::{
    ExactDistanceMetric, ExactVerifiedHit, ExactVerifyReport, HnswConfig, HnswIndex, MuveraConfig,
    MuveraEncoder, Quantized4BitVec, QuantizedVec, Rabitq4BitHnswIndex, Rabitq4BitQuery,
    exact_distance_score, exact_verify_ann_candidates, local_dense_embed, wht_orthogonal_rotate,
};
pub use vfs::{
    RetrievalTrajectory, TrajectoryStep, VfsEntry, VfsEntryKind, VfsGrepHit, VfsIndex,
    VfsSearchConfig, VfsSearchHit, VfsSearchResult, block_vfs_uri, node_vfs_uri, normalize_vfs_uri,
    vfs_cat, vfs_grep, vfs_ls, vfs_recursive_search, vfs_tree,
};
pub use working_canvas::{
    CanvasDrillDown, CanvasEdge, CanvasNode, CanvasNodeKind, CanvasStatus, PyramidDrillDown,
    PyramidLayer, PyramidLayerView, WorkingCanvas, can_agent_read_node_rbac, drill_down_pyramid,
    equipped_nodes_for_agent,
};
pub use xmemory::{
    XMemoryComponent, XMemoryConfig, XMemoryEpisode, XMemoryHierarchy, XMemoryIngestReport,
    XMemoryMessage, XMemoryRebalanceReport, XMemoryRetrieveConfig, XMemoryRetrieveResult,
    XMemoryTheme,
};
