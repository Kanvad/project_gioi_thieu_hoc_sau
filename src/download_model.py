from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit",
    local_dir="./Qwen2.5-1.5B-unsloth-4bit",
    local_dir_use_symlinks=False
)