# Open3D-PIMC

Open3D-PIMC is an Open-source Compiler Framework for 3D-DRAM based Processing-In-Memory Architecture. This project extracts hardware-agnostic abstractions from existing Graph/Eager hybrid inference, Graph Sharding, and N3D residency designs, for community discussion, prototyping, and later standardization. The core claim is to promote hierarchical sharding, 3D-DRAM data residency, object lifetime, and Graph/Eager boundaries into IR semantics that can be verified, transformed, and optimized.

---

## Terms and Abbreviations

| Term | Full Name | Description |
| --- | --- | --- |
| 3D-DRAM | Three-Dimensional Stacked Dynamic Random-Access Memory | DRAM dies vertically stacked to provide high capacity and internal memory bandwidth. |
| DRAM | Dynamic Random-Access Memory | Volatile memory technology commonly used for high-capacity system and accelerator memory. |
| ABI | Application Binary Interface | A binary-level contract covering calling conventions, data layouts, runtime entry points, and artifact interoperability. |
| JIT | Just-in-Time Compilation | Compilation performed at runtime for the current program, model, or input configuration. |
| AOT | Ahead-of-Time Compilation | Compilation performed before program execution or deployment. |
| PIM | Processing-in-Memory | A computing paradigm that places processing in or near the memory subsystem to reduce data movement. |
| Chiplet | Chiplet | A modular semiconductor die integrated with other dies in an advanced package. |
| GMem | Global Memory | The external or lower-bandwidth global memory tier, typically implemented using LPDDR or GDDR in this work. |
| L0 | Level-0 Local Storage | High-speed tile-local storage directly accessible by NPU compute cores. |
| LLM | Large Language Model | A language model with large-scale parameters and substantial computational and memory requirements. |
| LPDDR | Low-Power Double Data Rate SDRAM | A low-power DRAM standard commonly used as high-capacity external memory. |
| IR | Intermediate Representation | A compiler representation used between frontend graph capture and backend code generation. |
| MLIR | Multi-Level Intermediate Representation | A compiler infrastructure for representing and lowering programs through multiple abstraction levels. |
| N3D | Near-Compute 3D Memory | High-bandwidth 3D-stacked memory vertically integrated near compute and typically associated with an NPU tile. |
| NPU | Neural Processing Unit | A processor specialized for neural-network and tensor computations. |



---

3D-DRAM stacking places high-bandwidth memory next to compute chiplets, while multi-chiplet packaging scales compute, capacity, and yield in a modular way. Combined, chip performance is no longer determined only by peak operator throughput. It depends more on three system problems: which memory layer data lives in, how tensors are distributed across Chiplet/Die/Tile, and whether compute and communication can be co-scheduled at the right time.

Open3D-PIMC proposes an open AI compiler system for this class of chips. It takes mainstream frameworks such as PyTorch as the frontend, uses Graph/Eager hybrid execution for dynamic models, expresses topology, sharding, near-memory residency, lifetime, and asynchronous data movement in layered IR, and generates device code through pluggable backends. The core open-source layer is not bound to a specific ISA. Vendors can provide proprietary or open cost models, schedulers, and codegen plugins while keeping the frontend, IR, and runtime ABI compatible.

---

## Background

### Typical 3D Chip Architecture

The figure below shows a typical 3D-DRAM multi-chiplet processing-in-memory architecture. An AI accelerator consists of multiple chiplets/dies. Compute chiplets and DRAM memory chiplets are integrated both horizontally and vertically through advanced packaging or bonding. Each NPU Tile has its own L0/L1, plus high-bandwidth 3D-DRAM stacked above the compute Tile.

![Figure 1 Multi-chiplet processing-in-memory architecture based on 3D-DRAM](Open3D-PIMC-proposal-assets/fig1-3d-dram-chiplet-architecture.png)

### From Operator Acceleration to Data-System Optimization

Traditional GPU/NPU compilers usually treat external device memory or global memory as the main large-capacity store. Optimization then focuses on operator fusion, on-chip SRAM reuse, and instruction-level scheduling. 3D-DRAM stacking changes that assumption: near-memory N3D offers much higher usable bandwidth than external LPDDR/GMem, and a shorter data path near each Tile. Whether weights, KV Cache, activations, and communication buffers reside in N3D often matters more than squeezing a little more compute utilization out of a single kernel.

Multi-chiplet designs also introduce an explicit hierarchy. A logical device may contain multiple Chiplets, each Chiplet contains multiple Dies, each Die contains multiple Tiles, and each Tile has local compute plus a private or near-private N3D region. Tensor layout must answer all of: which dimension to split, which device level to map to, which memory layer each shard lives in, and which collective to use for cross-level communication. If that information exists only in handwritten kernels or runtime scripts, the compiler cannot optimize the full graph or verify correctness.

### Four Gaps in Existing AI Compiler Stacks

- **Insufficient memory-hierarchy expression.** Generic tensor IR usually only distinguishes host/device or global/shared/local. It cannot express bandwidth asymmetry among GMem, N3D, and L0, residency policy, or lifetimes that span multiple inference runs.
- **Sharding is disconnected from topology.** Existing parallelism is usually expressed as ranks or a flat mesh. It cannot naturally capture Chiplet/Die/Tile scopes, and it is hard to lower shard transforms to the matching AllGather, ReduceScatter, or AllToAll at each level.
- **Dynamic inference conflicts with whole-graph compilation.** LLM inference includes dynamic token counts, variable context, Paged Attention, MoE routing, and user-defined ops. Forcing a fully static graph increases compile latency or graph breaks; pure Eager loses cross-operator dataflow optimization.
- **Compile artifacts are hard to reuse.** Multi-process, multi-rank, and service-restart scenarios need a stable cache key over topology, dtype, dynamic ranges, and IR/ABI versions, without putting weight values into the graph signature.

### Why a Compiler, Not More Handwritten Kernels

Handwritten fused kernels still matter for a few hot operators, but they cannot solve whole-graph data placement, cross-level communication, lifetime, or dynamic boundaries by themselves. A compiler can jointly observe operator dependencies, tensor sizes, topology, memory capacity, and bandwidth cost across the model, then automatically choose sharding, eliminate redundant communication, keep large objects resident in near memory, and assemble multiple Graph regions and Eager calls into one executable plan.

---

## Overall AI Compiler Framework

![Figure 2 Open3D-PIMC layered compiler architecture and pluggable backends](Open3D-PIMC-proposal-assets/fig2-compiler-stack.png)

### Layered Architecture

| Layer | Main Responsibilities | Suggested Open Interfaces |
| --- | --- | --- |
| Framework adapter | Ingest PyTorch FX/export, ONNX, or other frontend graphs; register custom ops; keep Eager calls | Frontend Adapter, Custom Op Schema |
| Graph normalization and partition | Unify operator semantics; identify repeated blocks; split Graph/Eager regions by dynamism, support, and cost | Partition Policy, Capability Query |
| PIM Graph IR | Express model-level dataflow, symbolic shapes, side effects, and fusion candidates | Dialect, Verifier, Canonicalization |
| Topology and distribution IR | Express mesh, hierarchical scopes, layout, shard/reshard, and collectives | Topology Model, Sharding Interface |
| Memory and residency IR | Express GMem/N3D/L0, resource handles, lifetime, prefetch/flush, and capacity constraints | Memory Space, Residency Policy |
| Scheduling and device IR | Form tile-level execution, async DMA, pipelining, barriers, and MegaKernel regions | Cost Model, Scheduler, Kernel ABI |
| Backend and artifacts | Instruction selection, binary generation, linking, signing, and multi-version packaging | Backend Plugin, Artifact Format |
| Runtime | Load, bind resources, cache, schedule Graph/Eager, dynamic dispatch, and observability | Runtime ABI, Driver Adapter |

### End-to-End Compilation Flow

- The frontend captures model regions via `torch.compile(backend=...)`, AOT export, or other adapters, and keeps uncaptured calls as explicit Eager nodes.
- Normalization converts Python-level calls, non-standard aten combinations, and framework custom ops into a stable semantic operator set.
- Partition forms Graph Regions from dynamism, backend support, repeated blocks, compile budget, and estimated benefit. Attention or user-specified boundaries can serve as stable split points.
- Graph Lowering produces PIM Graph IR and attaches symbolic shapes, aliases, side effects, and resource information.
- Topology Planner selects or validates layouts on the Chiplet/Die/Tile mesh, inserts logical Shard primitives, and propagates them across operators.
- Communication Canonicalization eliminates inverse Shard pairs and materializes real collectives such as AllGather, ReduceScatter, and AllToAll.
- Residency Planner chooses GMem/N3D/L0 for weights, KV Cache, activations, and temporaries, and generates preload, prefetch, evict/flush, and capacity checks.
- Tile/Kernel Compiler performs local fusion, MegaKernel generation, pipeline scheduling, and device codegen.
- Artifact Manager looks up or writes the cache with a stable signature, and produces multi-version executables for dynamic buckets.
- Runtime binds real weights and cache objects, supports load-once/run-many, and schedules Graph/Eager boundaries.

### Graph/Eager Hybrid Execution

Hybrid execution should use a segmented executable plan rather than a simple graph break. Each plan consists of Graph Regions, Eager Calls, and resource boundaries. Boundaries explicitly carry tensor layout, memory space, synchronization, and alias information. The runtime uses that to decide whether layout conversion, device sync, or data movement is required.

The compiler supports two complementary paths:

- **Automatic partition.** The backend emits `PIM.eager.call` for unsupported or low-benefit ops, and wraps surrounding compilable regions as `PIM.graph.region`.
- **User boundaries.** The frontend recognizes `torch.compiler.disable` or equivalent markers and keeps the marked functions as Eager regions.

The default policy should fall back correctly. Diagnostics should report the fallback reason, bytes moved at the boundary, and potential optimization hints. Custom ops such as Paged Attention and fused MoE can be registered as native Graph ops by the backend, or run in Eager until that support is ready, so they do not block whole-model onboarding.

---

## Base Libraries and Tools

At this stage we open-source three components — raisa-inductor, vllm-raisa, and tx_torch_mlir — and provide downloadable binary packages so the full system can run. More components will be open-sourced in the near future.

### Binary Packages
  * Download all `.whl` and `.tgz` files from the [Release page](https://github.com/flagos-ai/Open3D-PIMC/releases/), then extract the `.tgz` files into the `third_party` directory.
  * `third_party` contains binary packages and libraries required for build and runtime:
    - raops-xxx.whl: high-performance operator library.
    - torch_raisa-xxx.whl: PyTorch extension, used similarly to CUDA, exposing `torch.raisa.xxx`.
    - cmodel.tgz: cmodel runtime dependencies.
    - llvm-toolchain.tgz: customized RISC-V compiler.
    - tx8be-mlir.tgz: graph compiler component.

### Source Code
  * The `source` directory contains project source code in three directories:
    - raisa-inductor is the custom torch compiler backend with FX Graph management and runtime.
    - vllm-raisa is the vLLM plugin for model inference on vendor hardware.
    - tx_torch_mlir is the torch-mlir plugin that converts FX graph → torch-mlir → tx8be mlir.

### Environment Setup
    source envsetup.sh


### Build
#### raisa-inductor
  ```
  cd raisa-inductor
  pip install vllm==0.20.0
  pip install torch==2.12.0
  pip install torchvision==0.27.0
  python setup.py bdist_wheel
  ```
#### vllm-raisa
  ```
  cd vllm-raisa
  pip install -r requirements-raisa.txt
  pip install setuptools_scm
  pip install -e . --no-build-isolation
  ```
#### tx_torch_mlir
  ```
  source scripts/regression_front.sh
  build_torch_mlir_front

  TORCH_MLIR_PYTHON_PACKAGE_VERSION=0.0.1 python setup.py bdist_wheel
  pip install dist/tx_torch_mlir-0.0.1-cp310-cp310-linux_x86_64.whl
  ```
### Tests
#### demo
- demo/test_compiler.py: captures a custom PyTorch network with `torch.compile`, then runs lowering and runtime through the raisa-inductor backend.
- Compile artifacts are stored under `~/.cache/raisa-inductor`. Override the path with `RAISA_INDUCTOR_CACHE_ROOT`.
- Disable graph compile cache with `RAISA_INDUCTOR_DISABLE_COMPILE_CACHE` (default is False).

  ```
  python demo/test_compiler.py
  ```

#### Run an LLM with vllm-raisa

  ```
  SPIKE_LOG_LEVEL=3 python raisa_test/test_model_offline.py --model-id path/to/Qwen3-8B --batch 1 --input-length 7 --max_new_tokens 1 --tp_size 1 --disable_eager
  ```

