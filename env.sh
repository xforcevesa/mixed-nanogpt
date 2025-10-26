HF_DIR=$(readlink -f ../hf)
mkdir -p ../hf
echo HF_DIR=$HF_DIR
export HF_HOME=$HF_DIR
export HF_DATASETS_CACHE=$HF_DIR
export HF_HUB_CACHE=$HF_DIR
export TRANSFORMERS_CACHE=$HF_DIR
export HF_ENDPOINT=https://hf-mirror.com