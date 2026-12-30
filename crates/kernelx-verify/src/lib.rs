//! Independent numerical verification arena for KERNELX (Phase P04).
//!
//! Candidates that fail any check in this crate receive **no** rankable performance score.

pub mod adversarial;
pub mod arena;
pub mod comparator;

pub use adversarial::{generate_adversarial_vec, AdversarialPattern};
pub use arena::{
    is_disqualifying, verify_gpu_fused_residual_rmsnorm_module, verify_gpu_rmsnorm_module,
    verify_gpu_softmax_module, verify_vector_add_suite, ArenaVerdict,
};
pub use comparator::{
    check_input_immutability, check_softmax_invariants, compare_elementwise, hash_f32_slice,
    ComparisonReport, VerificationFailureKind, OUTPUT_SENTINEL, REL_ERR_DENOM_FLOOR,
};
