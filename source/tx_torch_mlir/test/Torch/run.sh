

SCRIPT_DIR=$(dirname "$(realpath "$0")")

cd ""$SCRIPT_DIR"/../../build/bin/"

INPUT_FILE=$""$SCRIPT_DIR"/decompose-complex-ops.mlir"

echo $INPUT_FILE

#torch-mlir-opt -torch-decompose-complex-ops -split-input-file $INPUT_FILE 

torch-mlir-opt -torch-common-subfunction-extraction -split-input-file $INPUT_FILE 
