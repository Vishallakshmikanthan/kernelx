//! Read-only GPU thermal, clock, and power telemetry capture for benchmark context (P05-T02).

use serde::{Deserialize, Serialize};
use std::process::Command;

/// Sanitized thermal/clock snapshot (never captures private GPU UUIDs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalTelemetry {
    pub temperature_c: Option<u32>,
    pub graphics_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub power_draw_w: Option<f32>,
    pub pstate: Option<String>,
}

/// Queries live GPU thermal/clock state via `nvidia-smi`; returns `None` fields on CPU-only hosts.
#[must_use]
pub fn sample_gpu_telemetry() -> ThermalTelemetry {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu,clocks.current.graphics,clocks.current.memory,power.draw,pstate",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(output) = out else {
        return ThermalTelemetry {
            temperature_c: None,
            graphics_clock_mhz: None,
            memory_clock_mhz: None,
            power_draw_w: None,
            pstate: None,
        };
    };
    if !output.status.success() {
        return ThermalTelemetry {
            temperature_c: None,
            graphics_clock_mhz: None,
            memory_clock_mhz: None,
            power_draw_w: None,
            pstate: None,
        };
    }
    let line = String::from_utf8_lossy(&output.stdout);
    let cols: Vec<&str> = line.lines().next().unwrap_or("").split(',').collect();
    ThermalTelemetry {
        temperature_c: cols.first().and_then(|s| s.trim().parse::<u32>().ok()),
        graphics_clock_mhz: cols.get(1).and_then(|s| s.trim().parse::<u32>().ok()),
        memory_clock_mhz: cols.get(2).and_then(|s| s.trim().parse::<u32>().ok()),
        power_draw_w: cols.get(3).and_then(|s| s.trim().parse::<f32>().ok()),
        pstate: cols
            .get(4)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
    }
}
