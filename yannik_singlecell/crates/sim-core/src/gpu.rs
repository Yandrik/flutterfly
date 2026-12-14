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
        #[cfg(target_arch = "wasm32")]
        {
            wgpu::Backends::BROWSER_WEBGPU
        }
        #[cfg(all(target_os = "linux", not(target_arch = "wasm32")))]
        {
            wgpu::Backends::VULKAN
        }
        #[cfg(not(any(target_os = "linux", target_arch = "wasm32")))]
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

    /// The browser's GPU (WebGPU), preferring a discrete one. A browser offers a single adapter
    /// per request and no way to list them, so there is no GPU index.
    #[cfg(target_arch = "wasm32")]
    pub async fn new_browser() -> Result<Self> {
        let instance = Self::create_instance();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .context("This browser offers no WebGPU adapter")?;
        Self::from_adapter_async(instance, adapter, 0).await
    }

    /// Enumerate hardware GPUs in deterministic order (discrete GPUs first, excluding software CPU fallbacks
    /// unless no hardware adapter is present).
    #[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(not(target_arch = "wasm32"))]
    pub fn list_adapters() -> Vec<GpuAdapterInfo> {
        let instance = Self::create_instance();
        Self::enumerate_hardware_adapters(&instance)
            .into_iter()
            .enumerate()
            .map(|(index, adapter)| adapter_info(index, &adapter))
            .collect()
    }

    /// Create a headless `GpuContext` pinned to hardware GPU index `gpu_index` (0-based).
    #[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(not(target_arch = "wasm32"))]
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

    #[cfg(not(target_arch = "wasm32"))]
    fn from_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter, index: usize) -> Result<Self> {
        pollster::block_on(Self::from_adapter_async(instance, adapter, index))
    }

    async fn from_adapter_async(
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
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some(&format!("flutterfly-gpu-{index}")),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            // In a browser the error holds a JS value, which is not `Send`.
            .map_err(|error| anyhow::anyhow!("{error}"))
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

/// Runs `f` inside a validation error scope nested in one for `outer`, and returns the first
/// error either caught.
///
/// A browser hands error scopes back only asynchronously, so there `f`'s value comes back
/// unchecked and any error is logged once it arrives.
pub(crate) fn scoped<T>(
    device: &wgpu::Device,
    outer: wgpu::ErrorFilter,
    f: impl FnOnce() -> T,
) -> (T, Option<wgpu::Error>) {
    device.push_error_scope(outer);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    // Always pop both scopes before returning.
    let validation = device.pop_error_scope();
    let out = device.pop_error_scope();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let error = pollster::block_on(validation).or(pollster::block_on(out));
        (value, error)
    }
    #[cfg(target_arch = "wasm32")]
    {
        wasm_bindgen_futures::spawn_local(async move {
            if let Some(error) = validation.await.or(out.await) {
                tracing::error!("WebGPU error: {error}");
            }
        });
        (value, None)
    }
}

/// A copy of GPU memory on its way back to the CPU, read without blocking the thread.
///
/// Created once its copy is submitted. In a browser the bytes arrive only after control returns
/// to the event loop, so they must be awaited there; native code may simply block on them.
pub struct Readback {
    /// Polled natively; browsers drive mapping themselves.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    device: Arc<wgpu::Device>,
    staging: wgpu::Buffer,
    size: u64,
}

impl Readback {
    /// Copies `size` bytes of `buffer` from `offset` into a new staging buffer and submits it.
    pub(crate) fn copy(
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) -> Self {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("async readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async readback"),
        });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        queue.submit([encoder.finish()]);
        Self { device: device.clone(), staging, size }
    }

    /// Reads `size` bytes of `staging` (`MAP_READ`) once work already submitted has filled it.
    pub(crate) fn of(device: Arc<wgpu::Device>, staging: wgpu::Buffer, size: u64) -> Self {
        Self { device, staging, size }
    }

    /// The bytes, once the GPU has finished everything submitted before the copy.
    pub async fn bytes(self) -> Result<Vec<u8>> {
        let slice = self.staging.slice(..self.size);
        let (send, receive) = oneshot();
        slice.map_async(wgpu::MapMode::Read, send);
        // Native backends only run the callback from a poll; browsers run it on their own.
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        receive.await.context("readback mapping failed (GPU device lost?)")?;
        let bytes = slice.get_mapped_range().to_vec();
        self.staging.unmap();
        Ok(bytes)
    }
}

/// A single-use channel whose receiving end is a future, for GPU callbacks.
fn oneshot<T: Send + 'static>() -> (impl FnOnce(T) + Send + 'static, OneshotReceiver<T>) {
    let shared = Arc::new(std::sync::Mutex::new(OneshotSlot { value: None, waker: None }));
    let sender = shared.clone();
    let send = move |value: T| {
        let mut slot = sender.lock().unwrap_or_else(|e| e.into_inner());
        slot.value = Some(value);
        if let Some(waker) = slot.waker.take() {
            waker.wake();
        }
    };
    (send, OneshotReceiver(shared))
}

struct OneshotSlot<T> {
    value: Option<T>,
    waker: Option<std::task::Waker>,
}

struct OneshotReceiver<T>(Arc<std::sync::Mutex<OneshotSlot<T>>>);

impl<T> std::future::Future for OneshotReceiver<T> {
    type Output = T;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<T> {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match slot.value.take() {
            Some(value) => std::task::Poll::Ready(value),
            None => {
                slot.waker = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        }
    }
}
