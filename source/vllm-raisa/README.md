## vLLM_Raisa project

Based on [vLLM v0.20.0](https://github.com/vllm-project/vllm/releases/tag/v0.20.2), can run LLMs in TsingMicro hardwares.


## Model Support

| Model Name         | Model Link     |
|--------------------|----------------|------------|
| Qwen3-32B          | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) |
| DeepSeek-V4-Flash  | [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)


## Prepare Environment

### Get Models

Download safetensors from [Hugging Face](https://huggingface.co/models), [ModelScope](https://modelscope.cn/models), [gitee AI](https://ai.gitee.com/models).

### Docker Envs

#### Image、Container and Conda
```shell
docker pull hub.tsingmicro.com/tx8/ubuntu/xxx

docker run --privileged -td --restart always \
  --name <CONTAINER_NAME> \
  -v /dev:/dev \
  -v /tmp:/tmp \
  -v /lib/modules:/lib/modules \
  -v /sys:/sys
  -v <Model_PATH>:/models \
  -v /login_home/<YOUR_NAME>/toolchain:/login_home/<YOUR_NAME>/toolchain
  hub.tsingmicro.com/tx8/ubuntu/xxx

docker exec -it <CONTAINER_NAME> bash

wget http://192.168.1.153:9999/software/anaconda/Miniconda3-py310_24.4.0.0-Linux-x86_64.sh

./Miniconda3-py310_24.4.0.0-Linux-x86_64.sh

source /root/miniconda3/bin/activate

conda create --name vllm_raisa --clone base

conda activate vllm_raisa
```

#### Install git in env
```shell
export http_proxy=xxx
export https_proxy=xxx
export HTTP_PROXY=xxx
export HTTPS_PROXY=xxx

apt-get update && apt install git -y

unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY

```

## Rope、Code and whls

### Get
Get vllm-raisa、torch_raisa、txops from /login_home/<YOUR_NAME>/toolchain

### Compile and Install
#### Install OpenSource vLLM from Github
```shell
pip install vllm==0.20.0 --extra-index-url https://download.pytorch.org/whl/cpu --proxy=http://192.168.100.225:8889 -i https://pypi.tuna.tsinghua.edu.cn/simple
```
### Install vllm-raisa
```shell
cd vllm-raisa
pip install -r requirements-raisa.txt --extra-index-url https://download.pytorch.org/whl/cpu --proxy=http://192.168.100.225:8889 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install setuptools_scm --extra-index-url https://download.pytorch.org/whl/cpu --proxy=http://192.168.100.225:8889 -i https://pypi.tuna.tsinghua.edu.cn/simple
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
