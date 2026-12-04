use crate::sparse::{MappedMatrix, SparseExpert, SparseModel};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

struct GpuExpert {
    w1: CudaSlice<f32>,
    w2: CudaSlice<f32>,
    w3: Option<CudaSlice<f32>>,
    // Keep pinned buffers alive until their queued transfer has completed.
    _staging_w1: PinnedHostSlice<f32>,
    _staging_w2: PinnedHostSlice<f32>,
    _staging_w3: Option<PinnedHostSlice<f32>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridResult {
    pub output: Vec<f32>,
    pub gpu_experts: Vec<usize>,
    pub cpu_experts: Vec<usize>,
    pub prefetched_experts: Vec<usize>,
    pub vram_weight_bytes: usize,
    pub elapsed_us: u64,
}

pub struct CudaSparseExecutor {
    context: Arc<CudaContext>,
    compute: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    module: Arc<CudaModule>,
    attention: CudaSlice<f32>,
    cache: HashMap<usize, GpuExpert>,
    lru: VecDeque<usize>,
    max_resident: usize,
}

impl CudaSparseExecutor {
    pub fn new(model: &SparseModel, max_resident: usize) -> Result<Self, String> {
        if max_resident == 0 {
            return Err("VRAM cache capacity must be positive".into());
        }
        let context = CudaContext::new(0).map_err(|e| e.to_string())?;
        let compute = context.new_stream().map_err(|e| e.to_string())?;
        let transfer = context.new_stream().map_err(|e| e.to_string())?;
        let module = context
            .load_module(Ptx::from_src(include_str!("kernels.ptx")))
            .map_err(|e| e.to_string())?;
        let attention = transfer
            .clone_htod(&model.attention.values())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            context,
            compute,
            transfer,
            module,
            attention,
            cache: HashMap::new(),
            lru: VecDeque::new(),
            max_resident,
        })
    }

    fn pinned_copy(
        &self,
        matrix: &MappedMatrix,
    ) -> Result<(CudaSlice<f32>, PinnedHostSlice<f32>), String> {
        let values = matrix.values();
        let mut pinned =
            unsafe { self.context.alloc_pinned::<f32>(values.len()) }.map_err(|e| e.to_string())?;
        pinned
            .as_mut_slice()
            .map_err(|e| e.to_string())?
            .copy_from_slice(&values);
        let device = self
            .transfer
            .clone_htod(&pinned)
            .map_err(|e| e.to_string())?;
        Ok((device, pinned))
    }

    pub fn prefetch(&mut self, expert: &SparseExpert) -> Result<bool, String> {
        if self.cache.contains_key(&expert.id) {
            return Ok(false);
        }
        if self.cache.len() >= self.max_resident {
            if let Some(evicted) = self.lru.pop_front() {
                self.cache.remove(&evicted);
            }
        }
        let (w1, staging_w1) = self.pinned_copy(&expert.w1)?;
        let (w2, staging_w2) = self.pinned_copy(&expert.w2)?;
        let (w3, staging_w3) = if let Some(matrix) = &expert.w3 {
            let (device, pinned) = self.pinned_copy(matrix)?;
            (Some(device), Some(pinned))
        } else {
            (None, None)
        };
        self.cache.insert(
            expert.id,
            GpuExpert {
                w1,
                w2,
                w3,
                _staging_w1: staging_w1,
                _staging_w2: staging_w2,
                _staging_w3: staging_w3,
            },
        );
        self.lru.push_back(expert.id);
        Ok(true)
    }

    fn matvec_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("matvec")
            .map_err(|e| e.to_string())
    }
    fn add_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("weighted_add")
            .map_err(|e| e.to_string())
    }

    fn swiglu(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        count: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(count)
            .map_err(|e| e.to_string())?;
        let count = count as u32;
        let function = self
            .module
            .load_function("swiglu")
            .map_err(|e| e.to_string())?;
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(gate)
                .arg(up)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(count))
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn matvec(
        &self,
        weights: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        relu: bool,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows = rows as u32;
        let cols = cols as u32;
        let relu = u32::from(relu);
        let function = self.matvec_function()?;
        let config = LaunchConfig::for_num_elems(rows);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows)
                .arg(&cols)
                .arg(&relu)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn weighted_add(
        &self,
        output: &mut CudaSlice<f32>,
        input: &CudaSlice<f32>,
        weight: f32,
        count: usize,
    ) -> Result<(), String> {
        let count = count as u32;
        let function = self.add_function()?;
        let config = LaunchConfig::for_num_elems(count);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(output)
                .arg(input)
                .arg(&weight)
                .arg(&count)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|e| e.to_string())
    }

    pub fn vram_weight_bytes(&self) -> usize {
        self.attention.len() * 4
            + self
                .cache
                .values()
                .map(|e| (e.w1.len() + e.w2.len() + e.w3.as_ref().map_or(0, |w| w.len())) * 4)
                .sum::<usize>()
    }

    pub fn forward_hybrid(
        &mut self,
        model: &SparseModel,
        input: &[f32],
        selected: &[(usize, f32)],
    ) -> Result<HybridResult, String> {
        let started = Instant::now();
        if input.len() != model.manifest.dim || selected.is_empty() {
            return Err("invalid sparse input or empty selection".into());
        }
        if selected.iter().any(|(_, w)| !w.is_finite()) {
            return Err("non-finite gate weight".into());
        }
        let first = model
            .experts
            .iter()
            .find(|e| e.id == selected[0].0)
            .ok_or("unknown expert id")?;
        let mut prefetched = Vec::new();
        if self.prefetch(first)? {
            prefetched.push(first.id);
        }
        // First expert is required now; later prefetches overlap compute with CPU cold experts.
        self.transfer.synchronize().map_err(|e| e.to_string())?;
        let input_gpu = self.compute.clone_htod(input).map_err(|e| e.to_string())?;
        let activation_gpu = self.matvec(
            &self.attention,
            &input_gpu,
            model.manifest.dim,
            model.manifest.dim,
            false,
        )?;
        let mut merged = self
            .compute
            .alloc_zeros::<f32>(model.manifest.dim)
            .map_err(|e| e.to_string())?;
        let mut gpu_experts = Vec::new();
        let mut cpu_experts = Vec::new();
        let mut cpu_contributions = Vec::new();
        let mut cpu_activation = None;
        for &(id, weight) in selected {
            let expert = model
                .experts
                .iter()
                .find(|e| e.id == id)
                .ok_or("unknown expert id")?;
            if let Some(cached) = self.cache.get(&id) {
                let gate = self.matvec(
                    &cached.w1,
                    &activation_gpu,
                    model.manifest.hidden,
                    model.manifest.dim,
                    cached.w3.is_none(),
                )?;
                let hidden = if let Some(w3) = &cached.w3 {
                    let up = self.matvec(
                        w3,
                        &activation_gpu,
                        model.manifest.hidden,
                        model.manifest.dim,
                        false,
                    )?;
                    self.swiglu(&gate, &up, model.manifest.hidden)?
                } else {
                    gate
                };
                let output = self.matvec(
                    &cached.w2,
                    &hidden,
                    model.manifest.dim,
                    model.manifest.hidden,
                    false,
                )?;
                self.weighted_add(&mut merged, &output, weight, model.manifest.dim)?;
                gpu_experts.push(id);
            } else {
                let activation = match &cpu_activation {
                    Some(values) => values,
                    None => cpu_activation.insert(model.attention.mul(input)?),
                };
                cpu_contributions.push((expert.cpu_forward(activation)?, weight));
                cpu_experts.push(id);
                if self.prefetch(expert)? {
                    prefetched.push(id);
                }
            }
        }
        for (values, weight) in cpu_contributions {
            let mut pinned = unsafe { self.context.alloc_pinned::<f32>(values.len()) }
                .map_err(|e| e.to_string())?;
            pinned
                .as_mut_slice()
                .map_err(|e| e.to_string())?
                .copy_from_slice(&values);
            let gpu_values = self
                .compute
                .clone_htod(&pinned)
                .map_err(|e| e.to_string())?;
            self.weighted_add(&mut merged, &gpu_values, weight, model.manifest.dim)?;
        }
        let output = self
            .compute
            .clone_dtoh(&merged)
            .map_err(|e| e.to_string())?;
        Ok(HybridResult {
            output,
            gpu_experts,
            cpu_experts,
            prefetched_experts: prefetched,
            vram_weight_bytes: self.vram_weight_bytes(),
            elapsed_us: started.elapsed().as_micros() as u64,
        })
    }
}
