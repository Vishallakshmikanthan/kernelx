//! Static HTML report generator rendered exclusively from real persisted run data.

use crate::runner::RunInspection;
use kernelx_core::{KernelxError, Result};
use kernelx_search::EvaluationOutcome;
use std::fmt::Write as _;
use std::path::Path;

/// Renders a portable, self-contained static HTML report strictly from real [`RunInspection`] data.
pub fn write_static_html_report(insp: &RunInspection, out_path: &Path) -> Result<()> {
    let mut html = String::with_capacity(8192);
    let m = &insp.manifest;
    let s = &insp.summary;
    let best_us = s
        .best_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us());
    let base_us = s
        .baseline_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us());
    let max_lat = s
        .records
        .iter()
        .filter_map(|r| r.outcome.rankable_latency_us())
        .fold(1.0_f64, f64::max);

    let mode_badge = format!("{}", m.execution_mode).to_uppercase();
    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>KERNELX Report — {}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; line-height: 1.5; }}
  h1, h2 {{ color: #38bdf8; }}
  .badge {{ display: inline-block; padding: 0.25rem 0.65rem; border-radius: 6px; font-weight: 700; font-size: 0.85rem; background: #1e293b; border: 1px solid #38bdf8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1.25rem 0; }}
  .card {{ background: #1e293b; padding: 1rem; border-radius: 8px; border: 1px solid #334155; }}
  .metric {{ font-size: 1.35rem; font-weight: 700; color: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 0.55rem 0.75rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
  th {{ background: #0b1220; color: #94a3b8; }}
  .bar {{ height: 12px; background: #38bdf8; border-radius: 4px; }}
  .best {{ color: #4ade80; font-weight: 700; }}
  .fail {{ color: #f87171; font-weight: 700; }}
</style>
</head>
<body>
<h1>KERNELX Experiment Report: {}</h1>
<p><span class="badge">EXECUTION MODE: {}</span> &nbsp; <span class="badge">OP: {} {:?}</span> &nbsp; <span class="badge">STRATEGY: {} (seed {})</span></p>
<div class="grid">
  <div class="card"><div>Evaluations</div><div class="metric">{} ({} verified)</div></div>
  <div class="card"><div>Duplicates Skipped</div><div class="metric">{}</div></div>
  <div class="card"><div>Baseline Median</div><div class="metric">{}</div></div>
  <div class="card"><div>Best Verified Median</div><div class="metric">{}</div></div>
  <div class="card"><div>Decision</div><div class="metric">{:?}</div></div>
</div>
<h2>Candidate Evaluation Lineage</h2>
<table>
<thead><tr><th>#</th><th>Candidate</th><th>Gen</th><th>Block</th><th>Vec</th><th>Reduction</th><th>Unroll</th><th>RPB</th><th>Median (µs)</th><th>BW (GB/s)</th><th>Latency Bar</th></tr></thead>
<tbody>"#,
        escape_html(&m.run_id.0),
        escape_html(&m.run_id.0),
        escape_html(&mode_badge),
        escape_html(&m.op_name),
        m.workload_shape,
        escape_html(&m.strategy_name),
        m.seed,
        s.total_evaluations,
        s.verified_count,
        s.duplicates_skipped,
        base_us.map_or_else(|| "N/A".to_string(), |v| format!("{v:.2} µs")),
        best_us.map_or_else(|| "N/A".to_string(), |v| format!("{v:.2} µs")),
        s.decision,
    );

    let best_id = s.best_record.as_ref().map(|r| r.candidate_id.0.as_str());
    for rec in &s.records {
        let is_best = best_id == Some(rec.candidate_id.0.as_str());
        let g = &rec.genome;
        match &rec.outcome {
            EvaluationOutcome::Verified {
                median_us,
                effective_bandwidth_gbs,
                ..
            } => {
                let pct = ((median_us / max_lat) * 100.0).clamp(4.0, 100.0);
                let cls = if is_best { " class=\"best\"" } else { "" };
                let _ = writeln!(
                    html,
                    "<tr{cls}><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:?}</td><td>{}</td><td>{}</td><td>{:.2}</td><td>{:.1}</td><td><div class=\"bar\" style=\"width:{:.1}%\"></div></td></tr>",
                    rec.eval_index,
                    escape_html(&rec.candidate_id.0),
                    rec.generation,
                    g.block_threads,
                    g.vector_width,
                    g.reduction,
                    g.unroll_factor,
                    g.rows_per_block,
                    median_us,
                    effective_bandwidth_gbs,
                    pct
                );
            }
            other => {
                let _ = writeln!(
                    html,
                    "<tr class=\"fail\"><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:?}</td><td>{}</td><td>{}</td><td colspan=\"3\">UNRANKABLE: {:?}</td></tr>",
                    rec.eval_index,
                    escape_html(&rec.candidate_id.0),
                    rec.generation,
                    g.block_threads,
                    g.vector_width,
                    g.reduction,
                    g.unroll_factor,
                    g.rows_per_block,
                    other
                );
            }
        }
    }

    html.push_str(
        "</tbody></table>\n<p style=\"margin-top:2rem;color:#94a3b8;font-size:0.85rem;\">\
         Generated strictly from persisted KERNELX WAL and checkpoint records. No values fabricated or extrapolated.</p>\n</body>\n</html>\n",
    );

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| KernelxError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    std::fs::write(out_path, html.as_bytes()).map_err(|source| KernelxError::Io {
        path: out_path.display().to_string(),
        source,
    })
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
