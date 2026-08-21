
import torch
from torch.export import Dim
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import _extract_tensor_metadata, TensorMetadata

from transformers import AutoConfig, AutoTokenizer
from torch_mlir.model.modeling_llama import LlamaForCausalLM, LlamaModel

from torch_mlir import ir 
from torch_mlir.dialects import torch as torch_d

from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)

from torch_mlir import fx

model_path = "../Llama-3.2-1B-Instruct"

config = AutoConfig.from_pretrained(model_path)
model = LlamaForCausalLM(config).from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

messages = [
 #   {"role": "system", "content": "You are a pirate chatbot who always responds in pirate speak!"},
    {"role": "user", "content": "Who are you?"},
]
input_ids = tokenizer.apply_chat_template(
    messages, 
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt").to(model.device)

# Generate
generate_ids = model.generate(input_ids, max_length=100, do_sample=False, eos_token_id=tokenizer.eos_token_id)
responses = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

print("=" * 20 + "inference result" + "=" * 20)
print(responses)


in1 = torch.ones([1, 1024], dtype=torch.int64)
in2 = torch.ones([1, 1024], dtype=torch.int64)
in3 = 0 #torch.zeros([1], dtype=torch.int64)
in4 = []
in5 = torch.ones([1024], dtype=torch.int64)

in4_shape = []
for idx in range(config.num_hidden_layers):
            
    key_states = [torch.zeros(1, 
                             config.num_key_value_heads, 
                             config.max_position_embeddings, 
                             config.hidden_size // config.num_attention_heads,
                             dtype = torch.bfloat16) for i in range(config.pretraining_tp)]
    value_states = [torch.zeros(1, 
                               config.num_key_value_heads, 
                               config.max_position_embeddings, 
                               config.hidden_size // config.num_attention_heads,
                               dtype = torch.bfloat16) for i in range(config.pretraining_tp)]
    in4.append((key_states, value_states))
    in4_shape.append(({}, {}))


dim_seq = Dim("seq_len", max=1024)
dynamic_shapes = {
    "input_ids": {1: dim_seq},
    "position_ids": {1: dim_seq},
    'start_pos': None,
    "past_key_value_tensors": in4_shape,
    "cache_position": {0: dim_seq},
}


traced = symbolic_trace(LlamaModel(config).from_pretrained(model_path, torch_dtype=torch.bfloat16))

prog = torch.export.export(
    traced, args = (in1, in2, in3, in4, in5), 
#    dynamic_shapes = dynamic_shapes, 
    strict=False
) 

print("=" * 20 + "exported_program" + "=" * 20)
print(prog)

module = fx.export_and_import(
    prog,
    enable_ir_printing=True,
    verbose=True,
)


# context = ir.Context()
# torch_d.register_dialect(context)

# fx_importer = FxImporter(context=context)
# func = fx_importer.import_frozen_program(prog,)

# #print(func)
# print(fx_importer.module)

# backend_legal_op_arg_str = ""
# extra_library_file_name = ""
# option_string = (
#     "{"
#     + " tensor-parallel-size={}".format(config.pretraining_tp)
#     + " decompose-complex-ops=0"
#     + backend_legal_op_arg_str
#     + " extra-library="
#     + extra_library_file_name
#     + "}"
# )

# run_pipeline_with_repro_report(
#     fx_importer.module,
#     f"builtin.module(func.func(torch-match-quantized-custom-ops), torchdynamo-export-to-torch-backend-pipeline{option_string})",
#     "Lowering TorchFX IR -> Torch Backend IR",
#     enable_ir_printing=True,
# )

# print("=" * 20 + "output_graph" + "=" * 20)

# print(fx_importer.module)


def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

#export_bc_file(fx_importer.module, "output.bc")
