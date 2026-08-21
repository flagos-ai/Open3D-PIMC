# Automated Build Scripts

1. Download the `tx_torch_mlir`.

2. Edit `tx_torch_mlir/scripts/build_develop_environment.sh` and set the default `TX_TORCH_MLIR`.

3. From the `tx_torch_mlir` directory, run `./scripts/build_develop_environment.sh`. This builds the container, creates the virtual environment, installs pip packages, compiles the project, and runs tests.
