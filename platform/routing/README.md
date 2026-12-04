# jev

`jev` has two explicit paths:

1. **Prompt router:** a measured 384-dimensional CPU embedding from `all-minilm`, a persistent HNSW memory index, a trainable linear model gate, and a Kompact actor pinned to a CPU core. It ranks installed Ollama models, then asks selected models to generate on the GPU. The gate learns from `teach` examples and keeps a latency moving average for each model.
2. **Sparse inference backend:** project-local `jev-f32-moe-v1` and `jev-f32-moe-v2` manifests with memory-mapped `f32` weights. It keeps a shared projection and hot experts in GPU memory, stages weights in pinned host memory on a transfer stream, runs cold experts on the CPU, and merges activation vectors on the GPU. The backend checks CPU/GPU numerical parity with both a deterministic fixture and a layer imported from real TinyMoE weights.

The sparse backend evaluates a projection and expert FFN subgraph. The imported projection is Mixtral's attention **output** projection; it does not calculate self-attention. The backend does not yet tokenize or generate text with the imported model. Ollama does not expose the internal experts of its models to this backend, so the prompt router and sparse backend are separate.

Kompact diagnostics are sent to stderr; command results on stdout remain JSON so another local application can consume `route`, `solve`, or `activity` output.

## Workspace boundary

Project files, memory, gate weights, sparse model files, and build output must stay under this directory. The CLI rejects config, memory, gate, demo, and sparse manifest paths outside the project. Sparse manifests also reject weight paths that escape their model directory. `.cargo`, `.rustup`, `.toolchain`, `target`, and demo data are ignored by Git.

The optional Ollama adapter connects to the configured API endpoint. Using it requires an Ollama service and models; it is separate from the project-local sparse demo. Running `sparse-demo` does not use Ollama.

## Build with project-local tools

The toolchain and linker may be installed inside `.cargo`, `.rustup`, and `.toolchain`. In PowerShell, from this directory:

```powershell
$env:RUSTUP_HOME = Join-Path (Get-Location).Path '.rustup'
$env:CARGO_HOME = Join-Path (Get-Location).Path '.cargo'
$env:PATH = "$(Join-Path (Get-Location).Path '.toolchain\winlibs\mingw64\bin');$(Join-Path (Get-Location).Path '.cargo\bin');$env:PATH"
.\.cargo\bin\cargo.exe test
.\.cargo\bin\cargo.exe run -- bench-local 100
.\.cargo\bin\cargo.exe run -- sparse-demo
```

## Prompt routing commands

These commands use the Ollama adapter. `all-minilm:latest` must be available for CPU embeddings, plus at least one generative model for `route` or `solve`.

```powershell
cargo run -- models
cargo run -- route "write a Rust function"
cargo run -- solve "write a Rust function"
cargo run -- remember "Project prefers Rust for routing"
cargo run -- teach gemma3:1b "write a Rust function"
cargo run -- bench 100
cargo run -- interactive
```

Interactive commands are `/models`, `/route <prompt>`, `/activity <type> <description>`, `/remember <text>`, `/teach <installed-model> <example>`, and `/quit`. A plain line is solved. `bench` includes the CPU encoder; `bench-local` profiles only the project-local Kompact gate, queue, and core pinning.

Set `JEV_CONFIG`, `JEV_MEMORY`, or `JEV_GATE` to files **inside this project**. `jev.example.json` shows model and penalty settings. `jev-memory.json` and `jev-memory.hnsw` persist the memory index; `jev-gate.json` persists learned weights and observed latency. Routing uses a learned dot-product score minus cold transfer, GPU load, VRAM capacity, and observed latency costs. With no training examples, the gate is neutral and the hardware costs still apply.

## Sparse model format

`manifest.json` lists `dim`, `hidden`, `top_k`, one shared projection matrix, and experts with `w1` and `w2` files. Each file is row-major little-endian `f32`. Version 1 uses:

```text
activation = shared_projection × input
expert_i = w2_i × ReLU(w1_i × activation)
output = Σ gate_i × expert_i
```

Use `cargo run -- sparse-demo` to create a deterministic model under `demo-moe` and compare its CPU reference with two hybrid runs. Use `cargo run -- sparse-run demo-moe/manifest.json 1,0.5,-0.25,0.75 0:0.6,1:0.4` to run any compatible local manifest. The result includes which experts ran on CPU or GPU, which were prefetched, VRAM weight bytes, and maximum absolute parity error.

Version 2 adds a learned expert gate and `w3` matrices. It selects `top_k` experts from gate scores, then computes `w2 × (SiLU(w1 × activation) ⊙ (w3 × activation))`. The gate and matrices come from the imported SafeTensors weights. `auto` uses the imported gate and `top_k`; an explicit `id:weight` list is still supported.

### Small open model

The project-local `models/tinymoe` directory contains [FlameF0X/TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained), an MIT-licensed 100M parameter Mixtral model. Its SafeTensors file is pinned to revision `6d47b75c1739ea5d4f50ad98dd2cc73990d879da`, with SHA-256 `948d1beb521c48abc5c28cd01666cc64bfbf1ad00e0325c8443b352436738249`. The weights are kept under this project and ignored by Git. Import layer 0 with:

```powershell
cargo run -- import-mixtral models\tinymoe 0
$vector = (0..383 | ForEach-Object { [math]::Sin($_ * 0.17).ToString('R',[Globalization.CultureInfo]::InvariantCulture) }) -join ','
cargo run -- sparse-run models\tinymoe\jev-layer-0\manifest.json $vector auto
```

The first hybrid pass runs a cold expert on CPU while prefetching its weights. The second pass runs both selected experts from GPU memory. The output includes the selected IDs and gate weights, timings, residency, and comparison with the CPU reference. The model file and exported layer stay inside the project folder.

## Limits

- The sparse backend operates on activation vectors. The importer reads SafeTensors weights, but full token inference needs tokenizer, embeddings, normalization, self-attention, residuals, and all transformer layers.
- Prefetch overlap and small CPU/GPU activation transfers are implemented, but performance gains are hardware- and model-dependent. The benchmark and parity output should guide further optimization.
- Core pinning targets an available logical CPU. It does not identify physical performance cores or NUMA topology.
- Ollama's own scheduling and model residency are outside this process. Its GPU response is checked with `/api/ps`.
