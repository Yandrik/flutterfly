use std::sync::Arc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::info;

/// Metadata describing an enumerated GPU adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    pub max_storage_buffer_binding_size: u32,
    pub max_buffer_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
}

/// Shared WebGPU context (works headless on Vulkan/Metal/DX12 and with surfaces).
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: GpuAdapterInfo,
}

impl GpuContext {
    /// Preferred primary backends (Vulkan on Linux/Windows, Metal on macOS, DX12 on Windows).
    /// Excludes GL to prevent duplicate adapters on multi-GPU Linux boxes (e.g. 3x RX 7900).
    pub fn preferred_backends() -> wgpu::Backends {
        #[cfg(target_os = "linux")]
        {
            wgpu::Backends::VULKAN
        }
        #[cfg(not(target_os = "linux"))]
        {
            wgpu::Backends::PRIMARY
        }
    }

    pub fn create_instance() -> wgpu::Instance {
        // Parallel GPU tests can crash inside the Linux Vulkan loader during
        // simultaneous instance extension enumeration. Only serialize initialization.
        #[cfg(all(test, target_os = "linux"))]
        let _init = {
            static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            LOCK.lock().unwrap_or_else(|e| e.into_inner())
        };
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: Self::preferred_backends(),
            ..Default::default()
        })
    }

    /// Enumerate hardware GPUs in deterministic order (discrete GPUs first, excluding software CPU fallbacks
    /// unless no hardware adapter is present).
    pub fn enumerate_hardware_adapters(instance: &wgpu::Instance) -> Vec<wgpu::Adapter> {
        let all = instance.enumerate_adapters(Self::preferred_backends());
        let mut discrete: Vec<wgpu::Adapter> = Vec::new();
        let mut integrated: Vec<wgpu::Adapter> = Vec::new();
        let mut other: Vec<wgpu::Adapter> = Vec::new();

        for adapter in all {
            match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => discrete.push(adapter),
                wgpu::DeviceType::IntegratedGpu => integrated.push(adapter),
                wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => other.push(adapter),
                wgpu::DeviceType::Cpu => {}
            }
        }

        discrete.extend(integrated);
        discrete.extend(other);
        if discrete.is_empty() {
            return instance.enumerate_adapters(Self::preferred_backends());
        }
        discrete
    }

    /// List available GPU adapters for CLI / HTTP inspection.
    pub fn list_adapters() -> Vec<GpuAdapterInfo> {
        let instance = Self::create_instance();
        Self::enumerate_hardware_adapters(&instance)
            .into_iter()
            .enumerate()
            .map(|(index, adapter)| adapter_info(index, &adapter))
            .collect()
    }

    /// Create a headless `GpuContext` pinned to hardware GPU index `gpu_index` (0-based).
    pub fn new_headless(gpu_index: usize) -> Result<Self> {
        let instance = Self::create_instance();
        let adapters = Self::enumerate_hardware_adapters(&instance);
        anyhow::ensure!(
            !adapters.is_empty(),
            "No compatible WebGPU/Vulkan adapters found"
        );
        anyhow::ensure!(
            gpu_index < adapters.len(),
            "Requested GPU index {} out of range (found {} adapter(s))",
            gpu_index,
            adapters.len()
        );
        let adapter = adapters.into_iter().nth(gpu_index).unwrap();
        Self::from_adapter(instance, adapter, gpu_index)
    }

    /// Create a `GpuContext` compatible with a window surface (for `sim-viewer`), optionally pinning GPU index.
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        gpu_index: Option<usize>,
    ) -> Result<Self> {
        let adapters = Self::enumerate_hardware_adapters(&instance);
        let (idx, adapter) = if let Some(req_idx) = gpu_index {
            let ad = adapters
                .into_iter()
                .nth(req_idx)
                .with_context(|| format!("Requested GPU index {req_idx} not found"))?;
            anyhow::ensure!(
                ad.is_surface_supported(surface),
                "GPU {req_idx} ({}) does not support the window surface",
                ad.get_info().name
            );
            (req_idx, ad)
        } else {
            adapters
                .into_iter()
                .enumerate()
                .find(|(_, ad)| ad.is_surface_supported(surface))
                .context("No GPU adapter supports the window surface")?
        };
        Self::from_adapter(instance, adapter, idx)
    }

    fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        index: usize,
    ) -> Result<Self> {
        let info = adapter_info(index, &adapter);
        let al = adapter.limits();

        // Request generous storage buffer limits clamped to adapter capabilities
        // (supports both RTX 4090 24GB and AMD RX 7900 32GB via Mesa RADV without failing).
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: al
                .max_storage_buffer_binding_size
                .min(2 * 1024 * 1024 * 1024 - 256),
            max_buffer_size: al.max_buffer_size.min(4 * 1024 * 1024 * 1024),
            max_storage_buffers_per_shader_stage: al
                .max_storage_buffers_per_shader_stage
                .min(16),
            max_storage_textures_per_shader_stage: al
                .max_storage_textures_per_shader_stage
                .min(8),
            max_sampled_textures_per_shader_stage: al
                .max_sampled_textures_per_shader_stage
                .min(16),
            max_compute_workgroup_storage_size: al
                .max_compute_workgroup_storage_size
                .min(32768),
            max_compute_invocations_per_workgroup: al
                .max_compute_invocations_per_workgroup
                .min(512),
            max_compute_workgroup_size_x: al.max_compute_workgroup_size_x.min(512),
            max_compute_workgroup_size_y: al.max_compute_workgroup_size_y.min(256),
            max_compute_workgroups_per_dimension: al
                .max_compute_workgroups_per_dimension
                .min(65535),
            ..wgpu::Limits::default()
        };

        // Zero optional hardware features required (no shader-f16, no float32-filterable)!
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some(&format!("flutterfly-gpu-{index}")),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .with_context(|| format!("Failed to request WebGPU device for GPU {index} ({})", info.name))?;

        info!(
            gpu = index,
            name = %info.name,
            backend = %info.backend,
            driver = %info.driver_info,
            max_storage_binding_mb = info.max_storage_buffer_binding_size / (1024 * 1024),
            "Initialized WebGPU device"
        );

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            info,
        })
    }
}

fn adapter_info(index: usize, adapter: &wgpu::Adapter) -> GpuAdapterInfo {
    let raw = adapter.get_info();
    let lim = adapter.limits();
    GpuAdapterInfo {
        index,
        name: raw.name,
        backend: format!("{:?}", raw.backend),
        device_type: format!("{:?}", raw.device_type),
        vendor: raw.vendor,
        device: raw.device,
        driver: raw.driver,
        driver_info: raw.driver_info,
        max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
        max_buffer_size: lim.max_buffer_size,
        max_storage_buffers_per_shader_stage: lim.max_storage_buffers_per_shader_stage,
    }
}
