use crate::semantic::{elapsed_us, Encoding, LearnedGate};
use crate::{
    GpuState, JevInput, MoERoutePlan, ModelProfile, RouteTiming, RouterConfig, SelectedExpert,
};
use kompact::prelude::*;
use std::collections::HashSet;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[derive(Debug)]
struct GateRequest {
    input: JevInput,
    models: Vec<ModelProfile>,
    resident: HashSet<String>,
    gpu: GpuState,
    encoding: Encoding,
    memory_context: Vec<String>,
    memory_search_us: u64,
    gate: LearnedGate,
    config: RouterConfig,
    queued_at: Instant,
    reply: mpsc::Sender<Result<MoERoutePlan, String>>,
}

#[derive(ComponentDefinition)]
struct GateComponent {
    ctx: ComponentContext<Self>,
}

impl GateComponent {
    fn new() -> Self {
        Self {
            ctx: ComponentContext::uninitialised(),
        }
    }
}

ignore_lifecycle!(GateComponent);

impl Actor for GateComponent {
    type Message = GateRequest;

    fn receive_local(&mut self, request: Self::Message) -> HandlerResult {
        let queue_us = elapsed_us(request.queued_at.elapsed());
        let affinity_pinned = core_affinity::get_core_ids()
            .and_then(|ids| ids.last().copied())
            .is_some_and(core_affinity::set_for_current);
        let started = Instant::now();
        let mut result = semantic_route(
            &request.input,
            &request.models,
            &request.resident,
            request.gpu,
            &request.encoding.vector,
            request.memory_context,
            &request.gate,
            &request.config,
        );
        if let Ok(plan) = &mut result {
            plan.timing = RouteTiming {
                encoder_wall_us: request.encoding.wall_us,
                memory_search_us: request.memory_search_us,
                queue_us,
                gate_us: elapsed_us(started.elapsed()),
                affinity_pinned,
            };
        }
        let _ = request.reply.send(result);
        Ok(Handled::Ok)
    }
}

/// Kompact component with an explicit in-flight limit before messages enter the actor mailbox.
pub struct KompactRouter {
    system: Option<KompactSystem>,
    actor: ActorRef<GateRequest>,
    permits: Arc<(Mutex<usize>, Condvar)>,
    capacity: usize,
}

impl KompactRouter {
    pub fn start(capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("router capacity must be positive".into());
        }
        let mut config = KompactConfig::default();
        config.set_config_value(&kompact::config_keys::system::THREADS, 1usize);
        // Keep Kompact diagnostics off stdout so route/solve remain machine-readable JSON.
        let decorator = slog_term::TermDecorator::new().stderr().build();
        let drain = slog_term::FullFormat::new(decorator).build().fuse();
        let drain = slog_async::Async::new(drain).chan_size(1024).build().fuse();
        let logger = slog::Logger::root_typed(Arc::new(drain), slog::o!());
        config.logger(logger);
        let system = config
            .build()
            .wait()
            .map_err(|e| format!("Kompact startup: {e}"))?;
        let component = system.create(GateComponent::new);
        system.start(&component);
        let actor = component.actor_ref();
        Ok(Self {
            system: Some(system),
            actor,
            permits: Arc::new((Mutex::new(0), Condvar::new())),
            capacity,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        input: JevInput,
        models: Vec<ModelProfile>,
        resident: HashSet<String>,
        gpu: GpuState,
        encoding: Encoding,
        memory_context: Vec<String>,
        memory_search_us: u64,
        gate: LearnedGate,
        config: RouterConfig,
    ) -> Result<MoERoutePlan, String> {
        let (lock, wake) = &*self.permits;
        let mut count = lock.lock().map_err(|e| e.to_string())?;
        while *count >= self.capacity {
            count = wake.wait(count).map_err(|e| e.to_string())?;
        }
        *count += 1;
        drop(count);
        let (reply, receiver) = mpsc::channel();
        self.actor.tell(GateRequest {
            input,
            models,
            resident,
            gpu,
            encoding,
            memory_context,
            memory_search_us,
            gate,
            config,
            queued_at: Instant::now(),
            reply,
        });
        let result = receiver
            .recv()
            .map_err(|e| format!("Kompact router did not reply: {e}"))?;
        let mut count = lock.lock().map_err(|e| e.to_string())?;
        *count -= 1;
        wake.notify_one();
        result
    }
}

impl Drop for KompactRouter {
    fn drop(&mut self) {
        if let Some(system) = self.system.take() {
            let _ = system.shutdown().wait();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn semantic_route(
    input: &JevInput,
    models: &[ModelProfile],
    resident: &HashSet<String>,
    gpu: GpuState,
    embedding: &[f32],
    memory_context: Vec<String>,
    gate: &LearnedGate,
    config: &RouterConfig,
) -> Result<MoERoutePlan, String> {
    if models.is_empty() {
        return Err("No installed Ollama models".into());
    }
    if embedding.is_empty() {
        return Err("empty CPU embedding".into());
    }
    let mut selected: Vec<SelectedExpert> = models
        .iter()
        .filter(|model| {
            !model.name.to_ascii_lowercase().contains("embed") && model.name != config.encoder_model
        })
        .map(|model| {
            let hot = resident.contains(&model.name);
            let size_gb = model.size_bytes as f32 / 1_000_000_000.0;
            let cold_cost = if hot {
                0.0
            } else {
                config.cold_penalty * size_gb
            };
            let load_cost = config.gpu_load_penalty * gpu.utilization * size_gb;
            let capacity_cost = if gpu.available && !hot && model.size_bytes > gpu.free_bytes {
                0.5
            } else {
                0.0
            };
            SelectedExpert {
                model: model.name.clone(),
                score: gate.score(&model.name, embedding)
                    - cold_cost
                    - load_cost
                    - capacity_cost
                    - config.latency_penalty * gate.latency_ms(&model.name) / 1000.0,
                gate_weight: 0.0,
                device: if gpu.available { "gpu" } else { "cpu" }.into(),
                in_vram: hot,
            }
        })
        .collect();
    if selected.is_empty() {
        return Err("No generative model is installed".into());
    }
    selected.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.model.cmp(&b.model))
    });
    selected.truncate(config.top_k.max(1));
    let max = selected[0].score;
    let exps: Vec<f32> = selected.iter().map(|e| (e.score - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for (selected, exp) in selected.iter_mut().zip(exps) {
        selected.gate_weight = exp / sum;
    }
    Ok(MoERoutePlan {
        task_id: input.id(),
        active_experts: selected,
        memory_context,
        context_embedding: embedding.to_vec(),
        gpu,
        timing: RouteTiming::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_gate_controls_route() {
        let input = JevInput::Prompt {
            id: 1,
            text: "question".into(),
        };
        let models = vec!["a", "b"]
            .into_iter()
            .map(|name| ModelProfile {
                name: name.into(),
                size_bytes: 1,
            })
            .collect::<Vec<_>>();
        let mut gate = LearnedGate::default();
        for _ in 0..20 {
            gate.train("b", &["a".into(), "b".into()], &[1.0, 0.0], 0.5)
                .unwrap();
        }
        let plan = semantic_route(
            &input,
            &models,
            &HashSet::new(),
            GpuState::default(),
            &[1.0, 0.0],
            vec![],
            &gate,
            &RouterConfig::default(),
        )
        .unwrap();
        assert_eq!(plan.active_experts[0].model, "b");
    }
}
