use crate::sparse::{ExpertSpec, SparseManifest};
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

fn export_tensor(
    tensors: &SafeTensors<'_>,
    name: &str,
    shape: &[usize],
    out: &Path,
) -> Result<(), String> {
    let tensor = tensors
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != shape {
        return Err(format!(
            "{name} has dtype {:?} and shape {:?}, expected F32 {shape:?}",
            tensor.dtype(),
            tensor.shape()
        ));
    }
    fs::write(out, tensor.data()).map_err(|e| e.to_string())
}

/// Export one Mixtral layer into the project-local f32 expert format.
/// The resulting model evaluates the attention output projection and MoE FFN subgraph.
pub fn import_mixtral_layer(
    source: &Path,
    destination: &Path,
    layer: usize,
) -> Result<PathBuf, String> {
    let config: Value =
        serde_json::from_slice(&fs::read(source.join("config.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if config["model_type"].as_str() != Some("mixtral") {
        return Err("source is not a Mixtral model".into());
    }
    let dim = config["hidden_size"]
        .as_u64()
        .ok_or("missing hidden_size")? as usize;
    let hidden = config["intermediate_size"]
        .as_u64()
        .ok_or("missing intermediate_size")? as usize;
    let expert_count = config["num_local_experts"]
        .as_u64()
        .ok_or("missing num_local_experts")? as usize;
    let top_k = config["num_experts_per_tok"]
        .as_u64()
        .ok_or("missing num_experts_per_tok")? as usize;
    let layer_count = config["num_hidden_layers"]
        .as_u64()
        .ok_or("missing num_hidden_layers")? as usize;
    if layer >= layer_count
        || dim == 0
        || hidden == 0
        || expert_count == 0
        || top_k == 0
        || top_k > expert_count
    {
        return Err("invalid Mixtral layer dimensions".into());
    }
    let file = File::open(source.join("model.safetensors")).map_err(|e| e.to_string())?;
    let mapped = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
    let tensors = SafeTensors::deserialize(&mapped).map_err(|e| e.to_string())?;
    fs::create_dir_all(destination).map_err(|e| e.to_string())?;
    let prefix = format!("model.layers.{layer}");
    export_tensor(
        &tensors,
        &format!("{prefix}.self_attn.o_proj.weight"),
        &[dim, dim],
        &destination.join("attention-o-proj.f32"),
    )?;
    export_tensor(
        &tensors,
        &format!("{prefix}.block_sparse_moe.gate.weight"),
        &[expert_count, dim],
        &destination.join("gate.f32"),
    )?;
    let mut experts = Vec::with_capacity(expert_count);
    for id in 0..expert_count {
        let expert_prefix = format!("{prefix}.block_sparse_moe.experts.{id}");
        let w1 = format!("expert-{id}-w1.f32");
        let w2 = format!("expert-{id}-w2.f32");
        let w3 = format!("expert-{id}-w3.f32");
        export_tensor(
            &tensors,
            &format!("{expert_prefix}.w1.weight"),
            &[hidden, dim],
            &destination.join(&w1),
        )?;
        export_tensor(
            &tensors,
            &format!("{expert_prefix}.w2.weight"),
            &[dim, hidden],
            &destination.join(&w2),
        )?;
        export_tensor(
            &tensors,
            &format!("{expert_prefix}.w3.weight"),
            &[hidden, dim],
            &destination.join(&w3),
        )?;
        experts.push(ExpertSpec {
            id,
            w1,
            w2,
            w3: Some(w3),
        });
    }
    let manifest = SparseManifest {
        format: "jev-f32-moe-v2".into(),
        dim,
        hidden,
        attention: "attention-o-proj.f32".into(),
        gate: Some("gate.f32".into()),
        top_k,
        experts,
    };
    let manifest_path = destination.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(manifest_path)
}
