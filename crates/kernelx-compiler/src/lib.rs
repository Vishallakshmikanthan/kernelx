//! Runtime NVRTC compiler, reviewed template renderer, and SHA-256 build cache (Phase P03).

pub mod cache;
pub mod flags;
pub mod template;
pub mod worker;

pub use cache::{compute_compile_cache_key, BuildArtifactRecord, CompileCache};
pub use flags::{validate_nvrtc_flags, ALLOWLISTED_NVRTC_FLAGS};
pub use template::{
    render_reviewed_template, CandidateParams, ReductionStrategy, RenderedKernel, TemplateOp,
    TEMPLATE_VERSION,
};
pub use worker::{check_supported_target_arch, CompileRequest, CompileResponse, CompileService};
