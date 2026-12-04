use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

fn member_path(root: &Path, name: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let relative = Path::new(name);
    if relative.is_absolute()
        || relative
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("sparse model path escapes its directory".into());
    }
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !path.starts_with(root) {
        return Err("sparse model path escapes its directory".into());
    }
    Ok(path)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpertSpec {
    pub id: usize,
    pub w1: String,
    pub w2: String,
    #[serde(default)]
    pub w3: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SparseManifest {
    pub format: String,
    pub dim: usize,
    pub hidden: usize,
    pub attention: String,
    #[serde(default)]
    pub gate: Option<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    pub experts: Vec<ExpertSpec>,
}

fn default_top_k() -> usize {
    2
}

pub struct MappedMatrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
}

impl MappedMatrix {
    fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let expected = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or("matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        // The mapped file is read-only and its length was checked above.
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self { mmap, rows, cols })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn values(&self) -> Vec<f32> {
        self.mmap
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err("matrix input dimension mismatch".into());
        }
        let mut output = vec![0.0; self.rows];
        for (row, out) in output.iter_mut().enumerate() {
            let start = row * self.cols * 4;
            let bytes = &self.mmap[start..start + self.cols * 4];
            for (word, value) in bytes.as_chunks::<4>().0.iter().zip(x) {
                let weight = f32::from_le_bytes(*word);
                *out += weight * value;
            }
        }
        Ok(output)
    }
}

pub struct SparseExpert {
    pub id: usize,
    pub w1: MappedMatrix,
    pub w2: MappedMatrix,
    pub w3: Option<MappedMatrix>,
}

impl SparseExpert {
    pub fn cpu_forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut hidden = self.w1.mul(x)?;
        if let Some(w3) = &self.w3 {
            let up = w3.mul(x)?;
            for (gate, up) in hidden.iter_mut().zip(up) {
                *gate = (*gate / (1.0 + (-*gate).exp())) * up;
            }
        } else {
            for value in &mut hidden {
                *value = value.max(0.0);
            }
        }
        self.w2.mul(&hidden)
    }
}

pub struct SparseModel {
    pub manifest: SparseManifest,
    pub attention: MappedMatrix,
    pub gate: Option<MappedMatrix>,
    pub experts: Vec<SparseExpert>,
}

impl SparseModel {
    pub fn load(manifest_path: &Path) -> Result<Self, String> {
        let manifest: SparseManifest =
            serde_json::from_slice(&fs::read(manifest_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if !["jev-f32-moe-v1", "jev-f32-moe-v2"].contains(&manifest.format.as_str())
            || manifest.dim == 0
            || manifest.hidden == 0
            || manifest.experts.is_empty()
            || manifest.top_k == 0
            || manifest.top_k > manifest.experts.len()
        {
            return Err("unsupported or empty sparse model manifest".into());
        }
        let root = manifest_path
            .parent()
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let attention = MappedMatrix::open(
            &member_path(&root, &manifest.attention)?,
            manifest.dim,
            manifest.dim,
        )?;
        let gate = manifest
            .gate
            .as_ref()
            .map(|name| {
                MappedMatrix::open(
                    &member_path(&root, name)?,
                    manifest.experts.len(),
                    manifest.dim,
                )
            })
            .transpose()?;
        let mut experts = Vec::new();
        for spec in &manifest.experts {
            if manifest.format == "jev-f32-moe-v2" && spec.w3.is_none() {
                return Err("v2 experts require w3".into());
            }
            if experts.iter().any(|e: &SparseExpert| e.id == spec.id) {
                return Err("duplicate expert id".into());
            }
            experts.push(SparseExpert {
                id: spec.id,
                w1: MappedMatrix::open(
                    &member_path(&root, &spec.w1)?,
                    manifest.hidden,
                    manifest.dim,
                )?,
                w2: MappedMatrix::open(
                    &member_path(&root, &spec.w2)?,
                    manifest.dim,
                    manifest.hidden,
                )?,
                w3: spec
                    .w3
                    .as_ref()
                    .map(|name| {
                        MappedMatrix::open(
                            &member_path(&root, name)?,
                            manifest.hidden,
                            manifest.dim,
                        )
                    })
                    .transpose()?,
            });
        }
        Ok(Self {
            manifest,
            attention,
            gate,
            experts,
        })
    }

    pub fn select_experts(&self, input: &[f32], k: usize) -> Result<Vec<(usize, f32)>, String> {
        let gate = self
            .gate
            .as_ref()
            .ok_or("model manifest has no expert gate")?;
        if k == 0 || k > self.experts.len() {
            return Err("invalid expert top-k".into());
        }
        let activation = self.attention.mul(input)?;
        let scores = gate.mul(&activation)?;
        let mut ranked: Vec<_> = self
            .experts
            .iter()
            .zip(scores)
            .map(|(expert, score)| (expert.id, score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(k);
        let max = ranked[0].1;
        let total: f32 = ranked.iter().map(|(_, score)| (score - max).exp()).sum();
        Ok(ranked
            .into_iter()
            .map(|(id, score)| (id, (score - max).exp() / total))
            .collect())
    }

    pub fn cpu_forward(
        &self,
        input: &[f32],
        selected: &[(usize, f32)],
    ) -> Result<Vec<f32>, String> {
        if input.len() != self.manifest.dim {
            return Err("sparse model input dimension mismatch".into());
        }
        let activation = self.attention.mul(input)?;
        let mut output = vec![0.0; self.manifest.dim];
        for &(id, weight) in selected {
            if !weight.is_finite() {
                return Err("invalid gate weight".into());
            }
            let expert = self
                .experts
                .iter()
                .find(|e| e.id == id)
                .ok_or("unknown expert id")?;
            let result = expert.cpu_forward(&activation)?;
            for (out, value) in output.iter_mut().zip(result) {
                *out += weight * value;
            }
        }
        Ok(output)
    }
}

fn write_matrix(path: &Path, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

/// Creates a small deterministic fixture to verify CPU/GPU parity. It is not a language model.
pub fn create_demo(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 4;
    let hidden = 6;
    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.025 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;
    let mut experts = Vec::new();
    for id in 0..3 {
        let w1: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 3) % 11) as f32 * 0.03 - 0.1)
            .collect();
        let w2: Vec<f32> = (0..dim * hidden)
            .map(|i| ((i + id * 5) % 13) as f32 * 0.02 - 0.08)
            .collect();
        let a = format!("expert-{id}-w1.f32");
        let b = format!("expert-{id}-w2.f32");
        write_matrix(&root.join(&a), &w1)?;
        write_matrix(&root.join(&b), &w2)?;
        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: None,
        });
    }
    let manifest = SparseManifest {
        format: "jev-f32-moe-v1".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: None,
        top_k: 2,
        experts,
    };
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_sparse_cpu_forward() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("jev-sparse-{}", std::process::id()));
        let path = create_demo(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();
        let output = model
            .cpu_forward(&[1.0, 0.5, -0.25, 0.75], &[(0, 0.6), (1, 0.4)])
            .unwrap();
        assert_eq!(output.len(), 4);
        assert!(output.iter().all(|x| x.is_finite()));
    }
}
