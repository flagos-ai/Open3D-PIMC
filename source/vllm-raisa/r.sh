

SPIKE_LOG_LEVEL=3 \
python \
raisa_test/test_model_offline.py \
--model-id \
/login_home/yinle/dev/project/mega_kernel/hf/hub/Qwen/Qwen3-0.6B  \
--batch \
1 \
--input-length \
7 \
--max_new_tokens \
1 \
--tp_size \
1 \
--disable_eager


