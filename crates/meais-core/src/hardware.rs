use std::collections::BTreeMap;
use std::process::Command;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sysinfo::System;

use crate::{MeaisError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub device_id: Option<String>,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub driver_version: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceGpuStats {
    pub used_vram_mb: u64,
    pub total_vram_mb: u64,
    pub temperature_c: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RamInfo {
    pub total_mb: u64,
    pub available_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub gpus: Vec<GpuInfo>,
    pub ram: RamInfo,
    pub probed_at: DateTime<Utc>,
}

impl HardwareProfile {
    pub fn probe() -> Result<Self> {
        Ok(Self {
            gpus: gpu_probe()?,
            ram: ram_probe(),
            probed_at: Utc::now(),
        })
    }
}

fn nvidia_smi_command() -> Command {
    #[allow(unused_mut)]
    let mut command = Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

pub fn gpu_probe() -> Result<Vec<GpuInfo>> {
    let output = match nvidia_smi_command()
        .args([
            "--query-gpu=name,uuid,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(MeaisError::io("running nvidia-smi", error)),
    };
    if !output.status.success() {
        tracing::warn!(
            status = ?output.status.code(),
            "GPU probe was unavailable; continuing without a discrete GPU profile"
        );
        return Ok(Vec::new());
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut devices = Vec::new();
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        match parse_gpu_line(line) {
            Some(device) => devices.push(device),
            None => tracing::warn!(line, "Ignoring an unrecognized GPU probe row"),
        }
    }
    Ok(devices)
}

pub fn inference_gpu_probe() -> Result<Option<InferenceGpuStats>> {
    let output = match nvidia_smi_command()
        .args([
            "--query-gpu=memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(MeaisError::io("running nvidia-smi", error)),
    };
    if !output.status.success() {
        return Ok(None);
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(parse_inference_gpu_line)
        .max_by_key(|gpu| gpu.total_vram_mb))
}

fn parse_inference_gpu_line(line: &str) -> Option<InferenceGpuStats> {
    let fields: Vec<_> = line.split(',').map(str::trim).collect();
    if fields.len() != 3 {
        return None;
    }
    Some(InferenceGpuStats {
        used_vram_mb: fields[0].parse().ok()?,
        total_vram_mb: fields[1].parse().ok()?,
        temperature_c: fields[2]
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite() && *value >= 0.0)
            .map(|value| value.round() as u32),
    })
}

pub fn ram_probe() -> RamInfo {
    let Ok(system) = System::new_all() else {
        return RamInfo {
            total_mb: 0,
            available_mb: 0,
        };
    };
    const BYTES_PER_MB: u64 = 1024 * 1024;
    RamInfo {
        total_mb: system.total_memory() / BYTES_PER_MB,
        available_mb: system.available_memory() / BYTES_PER_MB,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelReservation {
    pub model_id: String,
    pub vram_mb: u64,
    pub priority: i32,
    pub last_used: DateTime<Utc>,
    pub pinned: bool,
}

#[derive(Debug, Clone)]
pub struct ModelPark {
    total_vram_mb: u64,
    reservations: BTreeMap<String, ModelReservation>,
}

impl ModelPark {
    pub fn new(total_vram_mb: u64) -> Self {
        Self {
            total_vram_mb,
            reservations: BTreeMap::new(),
        }
    }

    pub fn total_vram_mb(&self) -> u64 {
        self.total_vram_mb
    }

    pub fn set_total_vram_mb(&mut self, total_vram_mb: u64) {
        self.total_vram_mb = total_vram_mb;
    }

    pub fn reserved_vram_mb(&self) -> u64 {
        self.reservations
            .values()
            .map(|reservation| reservation.vram_mb)
            .sum()
    }

    pub fn available_vram_mb(&self) -> u64 {
        self.total_vram_mb.saturating_sub(self.reserved_vram_mb())
    }

    pub fn can_fit(&self, vram_mb: u64) -> bool {
        self.available_vram_mb() >= vram_mb
    }

    pub fn reserve(
        &mut self,
        model_id: impl Into<String>,
        vram_mb: u64,
        priority: i32,
    ) -> Result<()> {
        let model_id = model_id.into();
        let previous = self
            .reservations
            .get(&model_id)
            .map(|reservation| reservation.vram_mb)
            .unwrap_or(0);
        let available = self.available_vram_mb().saturating_add(previous);
        if vram_mb > available {
            return Err(MeaisError::InsufficientVram {
                requested_mb: vram_mb,
                available_mb: available,
            });
        }
        let pinned = self
            .reservations
            .get(&model_id)
            .map(|reservation| reservation.pinned)
            .unwrap_or(false);
        self.reservations.insert(
            model_id.clone(),
            ModelReservation {
                model_id,
                vram_mb,
                priority,
                last_used: Utc::now(),
                pinned,
            },
        );
        Ok(())
    }

    pub fn release(&mut self, model_id: &str) -> Option<ModelReservation> {
        self.reservations.remove(model_id)
    }

    pub fn touch(&mut self, model_id: &str) -> bool {
        if let Some(reservation) = self.reservations.get_mut(model_id) {
            reservation.last_used = Utc::now();
            true
        } else {
            false
        }
    }

    pub fn set_pinned(&mut self, model_id: &str, pinned: bool) -> bool {
        if let Some(reservation) = self.reservations.get_mut(model_id) {
            reservation.pinned = pinned;
            true
        } else {
            false
        }
    }

    pub fn reservation(&self, model_id: &str) -> Option<&ModelReservation> {
        self.reservations.get(model_id)
    }

    pub fn reservations(&self) -> impl Iterator<Item = &ModelReservation> {
        self.reservations.values()
    }

    pub fn eviction_candidates(&self, required_mb: u64) -> Vec<ModelReservation> {
        if self.can_fit(required_mb) {
            return Vec::new();
        }
        let deficit = required_mb.saturating_sub(self.available_vram_mb());
        let mut candidates: Vec<_> = self
            .reservations
            .values()
            .filter(|reservation| !reservation.pinned)
            .cloned()
            .collect();
        candidates.sort_by(|left, right| {
            left.priority
                .cmp(&right.priority)
                .then_with(|| left.last_used.cmp(&right.last_used))
                .then_with(|| left.model_id.cmp(&right.model_id))
        });
        let mut reclaimed = 0;
        candidates
            .into_iter()
            .take_while(|reservation| {
                if reclaimed >= deficit {
                    return false;
                }
                reclaimed = reclaimed.saturating_add(reservation.vram_mb);
                true
            })
            .collect()
    }
}

fn parse_gpu_line(line: &str) -> Option<GpuInfo> {
    let fields: Vec<_> = line.split(',').map(str::trim).collect();
    if fields.len() != 5 {
        return None;
    }
    Some(GpuInfo {
        name: fields[0].into(),
        vendor: "NVIDIA".into(),
        device_id: Some(fields[1].into()),
        total_vram_mb: fields[2].parse().ok()?,
        free_vram_mb: fields[3].parse().ok()?,
        driver_version: Some(fields[4].into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_gpu_probe_uses_reported_memory_and_optional_temperature() {
        assert_eq!(
            parse_inference_gpu_line("12345, 24576, 67"),
            Some(InferenceGpuStats {
                used_vram_mb: 12_345,
                total_vram_mb: 24_576,
                temperature_c: Some(67),
            })
        );
        for (temperature, expected) in [("54.34", 54), ("36.84", 37), ("55", 55)] {
            assert_eq!(
                parse_inference_gpu_line(&format!("12345, 24576, {temperature}"))
                    .expect("valid memory row")
                    .temperature_c,
                Some(expected)
            );
        }
        assert_eq!(
            parse_inference_gpu_line("12345, 24576, [N/A]")
                .expect("valid memory row")
                .temperature_c,
            None
        );
        assert_eq!(parse_inference_gpu_line("malformed"), None);
    }
}
