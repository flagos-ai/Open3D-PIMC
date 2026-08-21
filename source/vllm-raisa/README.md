## vLLM_Raisa project

Based on [vLLM v0.20.0](https://github.com/vllm-project/vllm/releases/tag/v0.20.2).


## Prepare Environment

### Get Models

Download safetensors from [Hugging Face](https://huggingface.co/models), [ModelScope](https://modelscope.cn/models), [gitee AI](https://ai.gitee.com/models).

### Docker Envs

#### Conda
```shell

wget http://192.168.1.153:9999/software/anaconda/Miniconda3-py310_24.4.0.0-Linux-x86_64.sh

./Miniconda3-py310_24.4.0.0-Linux-x86_64.sh

source /root/miniconda3/bin/activate

conda create --name vllm_raisa --clone base

conda activate vllm_raisa
```

## Rope、Code and whls

### Get
Get vllm-raisa、torch_raisa、txops from $HOME/toolchain

### Compile and Install
#### Install OpenSource vLLM from Github
```shell
pip install vllm==0.20.0 --extra-index-url https://download.pytorch.org/whl/cpu
```
### Install vllm-raisa
```shell
cd vllm-raisa
pip install -r requirements-raisa.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install setuptools_scm --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-build-isolation
```
### Install torch-raisa && txops
```shell
cd txops
bash build.sh
pip install $(find -name *.whl) --force-reinstall (set LD_LIBRARY_PATH which txops needed)
cd torch_txda
bash build.sh
pip install $(find -name *.whl) --force-reinstall
```

## Offline and Server Test

### Offline Test
```shell
cd vllm-raisa
ENABLE_N3D=1 raisa_test/test_model_offline.py --model-id <MODEL_PATH> --batch 1 --input-length 7 --max_new_tokens 10 --tp_size 1
```
### Online Server Test
Refer to launch_server.py && send_requests.py inside the raisa_test folder

### Regression Test
TODO
