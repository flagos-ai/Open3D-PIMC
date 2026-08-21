# raisa-inductor

# Features
  - A custom backend for `torch.compile`, similar in role to `Inductor`. It compiles graphs captured by `torch dynamo` for TX8 hardware and performs `codegen`.


# Notes
 **If `uv` is not available in your environment, drop `uv` from all subsequent commands. `uv` commands are compatible with `pip`.**

# Dependencies
  - Required: torch>=2.12.0
  - Optional: use `uv` to create a virtual environment (not required; if you are not using `uv`, drop `uv` from the commands below):
    * Install uv (proxy may be required): `curl -LsSf https://astral.sh/uv/install.sh | sh` or `pip install uv`
    * `cd raisa-inductor && uv venv`
    * Activate the virtual environment: `source .venv/bin/activate`
  - Install Torch: `uv pip install torch==<version> --index-url https://download.pytorch.org/whl/cpu`


# Build
  - `cd raisa-inductor`. The build installs dependencies; a proxy may be required.
  - Local development build and install
    * `uv pip install -e .`
  - Build a wheel
    * `python -m build --wheel` or `python setup.py bdist_wheel`
    * Artifacts are written to `dist/`
  - Usage
    * `import raisa_inductor`

# Environment Variables
  - RAISA_INDUCTOR_CACHE_ROOT: storage path for compile artifacts; default is `~/.cache/raisa-inductor`
  - RAISA_INDUCTOR_DISABLE_COMPILE_CACHE: disable graph caching; default is False
  - RAISA_INDUCTOR_SAVE_FX_GRAPH: save raisa_inductor FX Graph inputs for debugging (off by default; set to 1 to enable)
  - RAISA_INDUCTOR_FX_GRAPH_DIR: directory for saved FX Graphs; default is `./raisa_fx_debug/`
  - RAISA_INDUCTOR_SAVE_SUBGRAPH_CODE: save debug info for split subgraphs (off by default; set to 1 to enable)
  - RAISA_INDUCTOR_SUBGRAPH_CODE_DIR: directory for subgraph debug info; default is `~/.cache/raisa-inductor/subgraph_debug`

# Compile Cache
  - After graph compilation, results are stored under `~/.cache/raisa_inductor/`. File names are the corresponding hash values. Override the location with `RAISA_INDUCTOR_CACHE_ROOT`.
  - Graph compile cache is enabled by default. Disable it with `RAISA_INDUCTOR_DISABLE_COMPILE_CACHE`.

# Tests
  - `cd test` && `python test_xxx`
  - Basic custom-backend test, to confirm `raisa_backend` can be invoked: `python test_compiler.py`
  - LLM block graph construction: `python test_llm_block.py`
  - FX Graph debugging: save and replay compile inputs, skipping torch.compile/dynamo to debug raisa_inductor directly
    * Save: `RAISA_INDUCTOR_SAVE_FX_GRAPH=1 python test/test_compiler.py`
    * Replay: `python test/test_load_fx_graph.py --input ./raisa_fx_debug/fx_graph_0000.pt`
  - Subgraph debugging: save subgraph code, input/output tensors, and compare CPU vs raisa backend results
    * Save: `RAISA_INDUCTOR_SAVE_SUBGRAPH_CODE=1 python test/test_compiler.py`
    * Run: `python ~/.cache/raisa-inductor/subgraph_debug/_test.py`
    * Select a subgraph: `python ~/.cache/raisa-inductor/subgraph_debug/_test.py --target submod_0`
    * Save inputs/golden to the artifact: `python .../_test.py --target submod_0 --save-golden`
    * For each subgraph, `_test.py` first runs the CPU reference via `submod_N.py`. For compiled subgraphs it uses `GraphExecutor.from_artifact` to infer on the raisa backend, then compares accuracy. Each output is printed as `PASS`/`FAIL` with dtype-specific tolerances: fp16/bf16→1e-2, fp32→1e-5, fp64→1e-8
    * Result files: CPU reference → `{output}_cpu.pt`, raisa kernel result → `{output}_raisa.pt`
    * `--save-golden`: write CPU-computed inputs/outputs (golden) as raw binaries, named from `input_file`/`golden_file` in the artifact's `node_0_0/model_info.json` (off by default)
    * Dedupe: subgraphs with the same structure hash (e.g. repeated transformer layers) keep debug info for the first instance only. `_io_trace.json` contains only unique subgraphs

# Directory Layout

```
├── raisa_inductor
│   ├── compiler.py              # Custom backend entry: normalization → passes → split → lowering → runtime
│   ├── graph_manager.py         # GraphManager: normalization, split, caching, lowering, runtime_init
│   ├── custom_ops.py            # Custom op registration (my_ops::paged_attention, etc.)
│   ├── graph_executor.py        # GraphExecutor: runtime inference engine (subclass of torch.fx.GraphModule)
│   │                            # __call__ dispatches by device (_infer_from_cpu / __infer_from_tx8)
│   │                            # from_artifact: rebuild executor from compile artifacts
│   ├── utils/                   # Shared utilities
│   │   ├── __init__.py          # Re-export all symbols
│   │   ├── _op_helpers.py       # Pass/op helpers: _target_name_static, _get_arg
│   │   ├── _graph_hash.py       # Graph structure hash: _graph_structure_hash (ignores node names)
│   │   ├── _py_codegen.py       # Generate Python test code for subgraphs
│   │   └── _debug.py            # Subgraph debug/test: save_debug_info, _test.py generation, binary IO, dedupe
│   ├── passes/
│   │   ├── __init__.py          # PassManager: orchestrates passes (cleanup → dce → metadata)
│   │   ├── patterns.py          # Operator fusion pattern definitions (search/replace functions)
│   │   ├── fusion_pass.py       # Operator fusion
│   │   ├── comm_ops_pass.py     # Communication op replacement
│   │   └── subgraph_pass.py     # Subgraph merge: merge trivial subgraphs to reduce subgraph count
│   ├── raisa_logger.py          # Custom logger
│   └── __init__.py
├── runtime/
│   └── rcs2/
│       ├── __init__.py          # Load txruntime (auto-locate .so under build/)
│       ├── src/                 # C++ runtime sources
│       │   ├── engine.cpp       # Engine: initialize / launch / launchAsync
│       │   ├── engine.hpp       # RCS_ASSERT macros, etc.
│       │   ├── module.cpp       # pybind11 bindings (txruntime Python extension)
│       │   ├── boot_param.h     # D_BootParamHead / D_BootParamTensorInfo
│       │   └── tensor.h         # txDataType_t / MemoryMode / LayoutMode
│       ├── build/               # CMake artifacts (txruntime .so + libruntime.so)
│       └── test/
│           └── test_txruntime.py
├── test/
│   ├── test_compiler.py         # Basic raisa_backend tests
│   ├── test_llm_block.py        # LLM BLOCK tests, including graph splitting
│   ├── test_load_fx_graph.py    # FX Graph replay debugging
│   ├── test_torch_raisa.py      # torch_raisa integration tests
│   ├── utils.py                 # Test helpers (RMSNorm, etc.)
│   └── __init__.py
├── README.md
├── setup.py
└── pyproject.toml
```
