//! Roofline diagnostic model and Nsight Compute (`ncu --csv`) importer (Phase P05-T03).

use kernelx_core::{KernelxError, Result};
use serde::{Deserialize, Serialize};

/// Primary hardware bottleneck classified by the Roofline model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckKind {
    MemoryBandwidthBound,
    ComputeBound,
}

/// Stated machine hardware ceilings (measured or documented reference assumptions—never fabricated).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RooflineCeiling {
    pub peak_fp32_gflops: f64,
    pub peak_memory_bandwidth_gbs: f64,
}

/// Roofline diagnostic summary for one benchmarked operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineDiagnostic {
    pub op_label: String,
    pub arithmetic_intensity_flop_per_byte: f64,
    pub ridge_point_flop_per_byte: f64,
    pub achieved_bandwidth_gbs: f64,
    pub achieved_gflops: f64,
    pub roofline_upper_bound_gflops: f64,
    pub bandwidth_utilization_pct: f64,
    pub bottleneck: BottleneckKind,
}

/// Computes roofline upper bound, ridge point, and bottleneck classification from real timings.
pub fn analyze_roofline(
    op_label: impl Into<String>,
    declared_bytes: u64,
    declared_flops: u64,
    median_latency_us: f64,
    ceiling: RooflineCeiling,
) -> Result<RooflineDiagnostic> {
    if declared_bytes == 0 || median_latency_us <= 0.0 || ceiling.peak_memory_bandwidth_gbs <= 0.0 {
        return Err(KernelxError::InvalidWorkload {
            reason: "roofline analysis requires positive bytes, latency, and bandwidth ceiling"
                .to_string(),
        });
    }
    #[allow(clippy::cast_precision_loss)]
    let bytes_f = declared_bytes as f64;
    #[allow(clippy::cast_precision_loss)]
    let flops_f = declared_flops as f64;

    let ai = flops_f / bytes_f;
    let ridge = ceiling.peak_fp32_gflops / ceiling.peak_memory_bandwidth_gbs;
    let achieved_bw = bytes_f / (median_latency_us * 1e3);
    let achieved_gf = flops_f / (median_latency_us * 1e3);
    let upper_bound = ceiling
        .peak_fp32_gflops
        .min(ceiling.peak_memory_bandwidth_gbs * ai);
    let bw_pct = (achieved_bw / ceiling.peak_memory_bandwidth_gbs) * 100.0;
    let bottleneck = if ai < ridge {
        BottleneckKind::MemoryBandwidthBound
    } else {
        BottleneckKind::ComputeBound
    };

    Ok(RooflineDiagnostic {
        op_label: op_label.into(),
        arithmetic_intensity_flop_per_byte: ai,
        ridge_point_flop_per_byte: ridge,
        achieved_bandwidth_gbs: achieved_bw,
        achieved_gflops: achieved_gf,
        roofline_upper_bound_gflops: upper_bound,
        bandwidth_utilization_pct: bw_pct,
        bottleneck,
    })
}

/// Imported metric row extracted from an Nsight Compute (`ncu --csv`) report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcuMetricRow {
    pub kernel_name: String,
    pub metric_name: String,
    pub metric_unit: String,
    pub metric_value: f64,
}

/// Parses simplified CSV rows exported by `ncu --csv` (`Kernel Name,Metric Name,Metric Unit,Metric Value`).
pub fn parse_ncu_csv_report(csv: &str) -> Result<Vec<NcuMetricRow>> {
    let mut rows = Vec::new();
    for (idx, line) in csv.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("==")
            || trimmed.starts_with('"') && trimmed.contains("Metric Name")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed
            .split(',')
            .map(|c| c.trim().trim_matches('"'))
            .collect();
        if cols.len() < 4 {
            continue;
        }
        if cols[1].eq_ignore_ascii_case("Metric Name") {
            continue;
        }
        let val =
            cols[3]
                .replace(',', "")
                .parse::<f64>()
                .map_err(|_| KernelxError::InvalidWorkload {
                    reason: format!(
                        "invalid NCU metric value '{}' at CSV line {}",
                        cols[3],
                        idx + 1
                    ),
                })?;
        rows.push(NcuMetricRow {
            kernel_name: cols[0].to_string(),
            metric_name: cols[1].to_string(),
            metric_unit: cols[2].to_string(),
            metric_value: val,
        });
    }
    Ok(rows)
}
