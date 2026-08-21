# Operator Test Framework

## Usage

```
# List all supported operators
python test_frame.py --list_ops

# Test all operators (run every test case for each operator)
python test_frame.py --op all

# Test all operators (at most 2 test cases per operator)
python test_frame.py --op all --num_tests 2

# Test all operators, skipping some
python test_frame.py --op all --skip_ops "embedding"

# Test all operators with a custom output directory
python test_frame.py --op all --output_dir "./my_test_results"

# Test a single operator
python test_frame.py --op linear --num_tests 1

# Use a custom TX8BE root directory
python test_frame.py --op linear --tx8be_root /data/tianyang/code/toolchain/compiler/mlir_hlo/tx8be-mlir/
```

## Directory Layout

```
tests/python/layer/
├── test_frame.py         # Test-framework entry (end-to-end operator checks)
├── utils.py              # BaseTestOp / BaseOpConfig / _resolve_dtype mapping
├── test_op/              # Operator definitions used by test_frame.py
│   ├── __init__.py       # Operator registry OP_REGISTRY + auto_register_ops()
│   ├── linear.py
│   ├── embedding.py
│   └── ...
├── unit_test/            # Standalone unit tests (pure PyTorch checks)
│   ├── test_linear.py
│   ├── test_embed.py
│   └── ...
```

## Conventions for New Operators

1. Config class names end with `Config` and inherit `BaseOpConfig`.
2. `TestXxx` inherits `BaseTestOp` and sets `CONFIG_CLS = XxxConfig` (config type conversion is handled automatically).
3. `_init_params` / `_create_weights` do not have to be overridden (the base class provides empty implementations).
4. `forward` must be implemented. `gen_input_data` can be omitted if the default random generation is sufficient.
5. dtype strings are mapped to `torch.dtype` via `utils._resolve_dtype()`.

End-to-end cases depend on the `tx8be-mlir` backend repo. Before running `test_frame.py`, source it in the same terminal:

```
source bemlir/scripts/regression.sh
```

If you hit a `'GLIBCXX_3.4.29' not found` error:

```
export PYTHONPATH=$(cd build && pwd)/python_packages/torch_mlir
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/torch_mlir/lib/:$LD_LIBRARY_PATH
```
