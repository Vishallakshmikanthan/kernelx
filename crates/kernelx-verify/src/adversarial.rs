//! Adversarial and boundary test input generators isolated from candidate proposals (P04-T02).

use kernelx_workload::registry::DeterministicRng;

/// Named adversarial input distribution pattern for thorough numerical testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdversarialPattern {
    UniformDefault,
    AllZeros,
    NearZeroTinyScale,
    ExtremeLogitsShift,
    AlternatingSignLarge,
}

/// Generates a deterministic finite `f32` vector for a given adversarial distribution and seed.
#[must_use]
pub fn generate_adversarial_vec(len: usize, pattern: AdversarialPattern, seed: u64) -> Vec<f32> {
    let mut rng = DeterministicRng::seeded(seed);
    match pattern {
        AdversarialPattern::UniformDefault => {
            (0..len).map(|_| rng.next_f32_in_range(-4.0, 4.0)).collect()
        }
        AdversarialPattern::AllZeros => vec![0.0_f32; len],
        AdversarialPattern::NearZeroTinyScale => (0..len)
            .map(|_| rng.next_f32_in_range(-1e-4, 1e-4))
            .collect(),
        AdversarialPattern::ExtremeLogitsShift => (0..len)
            .map(|_| 1000.0_f32 + rng.next_f32_in_range(-3.0, 3.0))
            .collect(),
        AdversarialPattern::AlternatingSignLarge => (0..len)
            .map(|i| {
                let mag = rng.next_f32_in_range(10.0, 50.0);
                if i % 2 == 0 {
                    mag
                } else {
                    -mag
                }
            })
            .collect(),
    }
}
