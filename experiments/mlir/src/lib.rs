//! Isolated Phase P10 tiny typed SSA elementwise IR:
//! constant folding, algebraic simplification, Mul+Add -> FMA fusion, dead code elimination,
//! `f64` semantic verification, and fused CUDA C++ kernel lowering.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Strongly typed SSA virtual register index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub usize);

/// Pure elementwise SSA operations.
#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    Input(String),
    Const(f32),
    Add(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Fma(ValueId, ValueId, ValueId),
    Silu(ValueId),
}

/// An SSA expression DAG with a single output root.
#[derive(Debug, Clone, PartialEq)]
pub struct IrModule {
    pub ops: Vec<IrOp>,
    pub output: ValueId,
}

impl IrModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            output: ValueId(0),
        }
    }

    pub fn push(&mut self, op: IrOp) -> ValueId {
        let id = ValueId(self.ops.len());
        self.ops.push(op);
        id
    }

    pub fn set_output(&mut self, id: ValueId) {
        self.output = id;
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.ops.len()
    }

    /// Evaluates the SSA IR at one element position in `f64` for exact pass-equivalence proofs.
    pub fn eval_f64(&self, env: &BTreeMap<String, f64>) -> Result<f64, String> {
        let mut vals = vec![0.0_f64; self.ops.len()];
        for (i, op) in self.ops.iter().enumerate() {
            vals[i] = match op {
                IrOp::Input(name) => *env
                    .get(name)
                    .ok_or_else(|| format!("missing input '{name}'"))?,
                IrOp::Const(c) => f64::from(*c),
                IrOp::Add(a, b) => vals[a.0] + vals[b.0],
                IrOp::Mul(a, b) => vals[a.0] * vals[b.0],
                IrOp::Fma(a, b, c) => vals[a.0].mul_add(vals[b.0], vals[c.0]),
                IrOp::Silu(x) => {
                    let z = vals[x.0];
                    if z >= 0.0 {
                        z / (1.0 + (-z).exp())
                    } else {
                        let ez = z.exp();
                        z * (ez / (1.0 + ez))
                    }
                }
            };
        }
        Ok(vals[self.output.0])
    }
}

impl Default for IrModule {
    fn default() -> Self {
        Self::new()
    }
}

/// Pass 1: Constant folding for finite `Const` operands.
#[must_use]
pub fn constant_fold(module: &IrModule) -> IrModule {
    let mut ops = module.ops.clone();
    for i in 0..ops.len() {
        let folded = match &ops[i] {
            IrOp::Add(a, b) => match (&ops[a.0], &ops[b.0]) {
                (IrOp::Const(x), IrOp::Const(y)) if (x + y).is_finite() => Some(IrOp::Const(x + y)),
                _ => None,
            },
            IrOp::Mul(a, b) => match (&ops[a.0], &ops[b.0]) {
                (IrOp::Const(x), IrOp::Const(y)) if (x * y).is_finite() => Some(IrOp::Const(x * y)),
                _ => None,
            },
            IrOp::Fma(a, b, c) => match (&ops[a.0], &ops[b.0], &ops[c.0]) {
                (IrOp::Const(x), IrOp::Const(y), IrOp::Const(z))
                    if x.mul_add(*y, *z).is_finite() =>
                {
                    Some(IrOp::Const(x.mul_add(*y, *z)))
                }
                _ => None,
            },
            IrOp::Silu(a) => match &ops[a.0] {
                IrOp::Const(z) => {
                    let v = *z / (1.0 + (-*z).exp());
                    v.is_finite().then_some(IrOp::Const(v))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(new_op) = folded {
            ops[i] = new_op;
        }
    }
    IrModule {
        ops,
        output: module.output,
    }
}

/// Pass 2: Algebraic identity simplification (`x + 0 -> x`, `x * 1 -> x`) and `Add(Mul(a, b), c) -> Fma(a, b, c)`.
#[must_use]
pub fn simplify_and_fuse_fma(module: &IrModule) -> IrModule {
    let mut ops = module.ops.clone();
    let mut aliases: Vec<ValueId> = (0..ops.len()).map(ValueId).collect();

    let resolve = |mut v: ValueId, aliases: &[ValueId]| -> ValueId {
        while aliases[v.0] != v {
            v = aliases[v.0];
        }
        v
    };

    for i in 0..ops.len() {
        let rewritten = match ops[i].clone() {
            IrOp::Add(a, b) => {
                let ra = resolve(a, &aliases);
                let rb = resolve(b, &aliases);
                if matches!(ops[rb.0], IrOp::Const(c) if c == 0.0) {
                    aliases[i] = ra;
                    ops[ra.0].clone()
                } else if matches!(ops[ra.0], IrOp::Const(c) if c == 0.0) {
                    aliases[i] = rb;
                    ops[rb.0].clone()
                } else if let IrOp::Mul(ma, mb) = ops[ra.0] {
                    IrOp::Fma(resolve(ma, &aliases), resolve(mb, &aliases), rb)
                } else if let IrOp::Mul(ma, mb) = ops[rb.0] {
                    IrOp::Fma(resolve(ma, &aliases), resolve(mb, &aliases), ra)
                } else {
                    IrOp::Add(ra, rb)
                }
            }
            IrOp::Mul(a, b) => {
                let ra = resolve(a, &aliases);
                let rb = resolve(b, &aliases);
                if matches!(ops[rb.0], IrOp::Const(c) if c == 1.0) {
                    aliases[i] = ra;
                    ops[ra.0].clone()
                } else if matches!(ops[ra.0], IrOp::Const(c) if c == 1.0) {
                    aliases[i] = rb;
                    ops[rb.0].clone()
                } else {
                    IrOp::Mul(ra, rb)
                }
            }
            IrOp::Fma(a, b, c) => IrOp::Fma(
                resolve(a, &aliases),
                resolve(b, &aliases),
                resolve(c, &aliases),
            ),
            IrOp::Silu(a) => IrOp::Silu(resolve(a, &aliases)),
            other => other,
        };
        ops[i] = rewritten;
    }

    let out = resolve(module.output, &aliases);
    IrModule { ops, output: out }
}

/// Pass 3: Backward-reachability Dead Code Elimination (DCE) with dense SSA ID compaction.
#[must_use]
pub fn dead_code_eliminate(module: &IrModule) -> IrModule {
    let mut live = BTreeSet::new();
    let mut stack = vec![module.output];
    while let Some(v) = stack.pop() {
        if !live.insert(v) {
            continue;
        }
        match &module.ops[v.0] {
            IrOp::Input(_) | IrOp::Const(_) => {}
            IrOp::Add(a, b) | IrOp::Mul(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            IrOp::Fma(a, b, c) => {
                stack.push(*a);
                stack.push(*b);
                stack.push(*c);
            }
            IrOp::Silu(a) => stack.push(*a),
        }
    }

    let mut remap = BTreeMap::new();
    let mut new_ops = Vec::with_capacity(live.len());
    for old_id in live {
        let new_id = ValueId(new_ops.len());
        remap.insert(old_id, new_id);
        let op = match &module.ops[old_id.0] {
            IrOp::Input(s) => IrOp::Input(s.clone()),
            IrOp::Const(c) => IrOp::Const(*c),
            IrOp::Add(a, b) => IrOp::Add(remap[a], remap[b]),
            IrOp::Mul(a, b) => IrOp::Mul(remap[a], remap[b]),
            IrOp::Fma(a, b, c) => IrOp::Fma(remap[a], remap[b], remap[c]),
            IrOp::Silu(a) => IrOp::Silu(remap[a]),
        };
        new_ops.push(op);
    }

    IrModule {
        ops: new_ops,
        output: remap[&module.output],
    }
}

/// Full optimization pipeline: Constant Folding -> Simplification/FMA Fusion -> DCE.
#[must_use]
pub fn optimize_pipeline(module: &IrModule) -> IrModule {
    let folded = constant_fold(module);
    let fused = simplify_and_fuse_fma(&folded);
    dead_code_eliminate(&fused)
}

/// Pass 4: Lowers an optimized SSA [`IrModule`] into a single fused, bounds-checked CUDA C++ kernel.
#[must_use]
pub fn lower_to_cuda_elementwise(module: &IrModule, kernel_name: &str) -> String {
    let mut inputs = Vec::new();
    let mut seen_inputs = BTreeSet::new();
    for op in &module.ops {
        if let IrOp::Input(name) = op {
            if seen_inputs.insert(name.clone()) {
                inputs.push(name.clone());
            }
        }
    }

    let mut out = String::with_capacity(1024);
    out.push_str(
        "__device__ __forceinline__ float silu_f32(float z) {\n\
         \x20   if (z >= 0.0f) return z / (1.0f + expf(-z));\n\
         \x20   float ez = expf(z);\n\
         \x20   return z * (ez / (1.0f + ez));\n\
         }\n",
    );
    let _ = writeln!(out, "extern \"C\" __global__ void {kernel_name}(");
    for inp in &inputs {
        let _ = writeln!(out, "    const float* __restrict__ {inp},");
    }
    out.push_str("    float* __restrict__ out,\n    unsigned long long n\n) {\n");
    out.push_str(
        "    unsigned long long idx = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n\
         \x20   if (idx >= n) return;\n",
    );

    for (i, op) in module.ops.iter().enumerate() {
        match op {
            IrOp::Input(name) => {
                let _ = writeln!(out, "    float v{i} = {name}[idx];");
            }
            IrOp::Const(c) => {
                let _ = writeln!(out, "    float v{i} = {c:.8e}f;");
            }
            IrOp::Add(a, b) => {
                let _ = writeln!(out, "    float v{i} = v{} + v{};", a.0, b.0);
            }
            IrOp::Mul(a, b) => {
                let _ = writeln!(out, "    float v{i} = v{} * v{};", a.0, b.0);
            }
            IrOp::Fma(a, b, c) => {
                let _ = writeln!(out, "    float v{i} = fmaf(v{}, v{}, v{});", a.0, b.0, c.0);
            }
            IrOp::Silu(a) => {
                let _ = writeln!(out, "    float v{i} = silu_f32(v{});", a.0);
            }
        }
    }

    let _ = writeln!(out, "    out[idx] = v{};\n}}", module.output.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimization_pipeline_folds_fuses_eliminates_dead_code_and_preserves_semantics() {
        // Worked example: silu((a * b + (2.0 * 3.0)) + 0.0) plus dead branch (a * 99.0).
        let mut m = IrModule::new();
        let a = m.push(IrOp::Input("a".to_string()));
        let b = m.push(IrOp::Input("b".to_string()));
        let c2 = m.push(IrOp::Const(2.0));
        let c3 = m.push(IrOp::Const(3.0));
        let c6 = m.push(IrOp::Mul(c2, c3));
        let prod = m.push(IrOp::Mul(a, b));
        let sum = m.push(IrOp::Add(prod, c6));
        let zero = m.push(IrOp::Const(0.0));
        let sum_zero = m.push(IrOp::Add(sum, zero));
        let out = m.push(IrOp::Silu(sum_zero));
        let dead_c = m.push(IrOp::Const(99.0));
        let _dead_mul = m.push(IrOp::Mul(a, dead_c));
        m.set_output(out);

        assert_eq!(m.node_count(), 12);
        let opt = optimize_pipeline(&m);
        // Only Input(a), Input(b), Const(6.0), Fma(a, b, 6.0), Silu(...) survive!
        assert_eq!(opt.node_count(), 5);
        assert!(opt.ops.iter().any(|op| matches!(op, IrOp::Fma(_, _, _))));
        assert!(opt
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::Const(c) if (*c - 6.0).abs() < 1e-6)));

        // Semantic equivalence check across diverse inputs.
        for &(av, bv) in &[(-2.5, 1.25), (0.0, 5.0), (1.5, -4.0), (3.0, 2.0)] {
            let mut env = BTreeMap::new();
            env.insert("a".to_string(), av);
            env.insert("b".to_string(), bv);
            let before = m.eval_f64(&env).expect("before");
            let after = opt.eval_f64(&env).expect("after");
            assert!((before - after).abs() < 1e-12);
        }

        // Lower to fused CUDA C++ kernel and inspect emitted FMA + SiLU instructions.
        let cuda = lower_to_cuda_elementwise(&opt, "ir_fused_silu_fma_f32");
        assert!(cuda.contains("extern \"C\" __global__ void ir_fused_silu_fma_f32("));
        assert!(cuda.contains("fmaf("));
        assert!(cuda.contains("silu_f32("));
        assert!(!cuda.contains("9.9"));
    }
}
