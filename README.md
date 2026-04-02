# Laptop Consultant Chatbot (Qwen2.5)

Chatbot tư vấn laptop sử dụng Qwen2.5-1.5B-Instruct với GGUF quantization.

## Mục tiêu

- Xây dựng chatbot tư vấn laptop tiếng Việt
- Chạy inference trên local
- Giao diện Streamlit thân thiện

## Cấu trúc thư mục

```
project/
├── notebooks/                       # Jupyter notebooks
│   ├── colab_fine_tune.ipynb       # Fine-tuning trên Google Colab
│   ├── laptop_data_eda.ipynb       # EDA dataset laptop
│   └── vietnamese_qa_eda.ipynb     # EDA dataset QA tiếng Việt
├── src/
│   ├── app.py                      # Streamlit app (chạy model GGUF)
│   ├── app_old_model.py            # Phiên bản cũ của app
│   ├── data_process.py             # Xử lý và merge datasets
│   ├── download_model.py           # Download model từ Hugging Face
│   └── prepare_data.py             # Download datasets
├── data/                           # Datasets (tự tạo khi chạy script)
├── models/                         # Model GGUF (download thủ công)
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

## Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Cài đặt PyTorch với CUDA

```bash
# Hoặc CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Build llama-cpp-python với CUDA (khuyến nghị)

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir
```

## Chuẩn bị dữ liệu

### Bước 1: Download datasets

```bash
python src/prepare_data.py
```

Script sẽ download:
- **Laptop dataset:** `WS12-11/laptop` (~1300 mẫu laptop)
- **Vietnamese QA dataset:** `5CD-AI/Vietnamese-Ecommerce-Alpaca` (~9000 mẫu QA tiếng Việt)

### Bước 2: Xử lý và merge datasets

```bash
python src/data_process.py
```

Script sẽ:
- Load và xử lý laptop dataset
- Load và lọc Vietnamese ecommerce dataset theo keywords
- Tạo handcrafted conversations
- Merge tất cả thành file `data/laptop_dataset_final.jsonl`

## Fine-tuning (Google Colab)

Fine-tuning được thực hiện trên Google Colab với GPU miễn phí:

1. Mở notebook [`notebooks/colab_fine_tune.ipynb`](notebooks/colab_fine_tune.ipynb)
2. Upload file `data/laptop_dataset_final.jsonl` lên Colab
3. Chạy các cells để fine-tune model
4. Export model đã fine-tune dạng GGUF

## Download Model

### Tải model GGUF

Tải model Qwen2.5-1.5B-Instruct quantized từ Hugging Face:

```bash
python src/download_model.py
```

Hoặc download thủ công từ:
- [Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit)

Đặt file `.gguf` vào thư mục `models/`

## Chạy Demo

```bash
streamlit run src/app.py
```

App sẽ chạy tại `http://localhost:8501`

## Yêu cầu hệ thống

### Inference (Local)
- **OS:** Windows / Linux / macOS
- **RAM:** 8GB+
- **GPU:** có hoặc không có (tùy vào `N_GPU_LAYERS` và `N_CTX`)
- **Storage:** 5GB+ cho model và dữ liệu

### Fine-tuning (Google Colab)
- **GPU:** T4 (miễn phí) hoặc A100 (Colab Pro)
- **Runtime:** Python 3 với GPU enabled

## Hyperparameters

```python
# Model
MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit"
MAX_SEQ_LENGTH = 2048

# LoRA
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0

# Training
NUM_EPOCHS = 3
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
WARMUP_STEPS = 10

# Inference
TEMPERATURE = 0.65
MAX_TOKENS = 512
N_GPU_LAYERS = -1  # Sử dụng tất cả GPU layers
N_CTX = 2048       # Context length
```

## Giải quyết vấn đề

| Vấn đề | Giải pháp |
|--------|-----------|
| Out of VRAM khi chạy GGUF | Giảm `N_GPU_LAYERS` xuống 10, `N_CTX` xuống 1024 trong [`app.py`](src/app.py:16) |
| Model không tìm thấy | Đảm bảo file `.gguf` nằm trong thư mục `models/` |
| Loss không giảm khi fine-tune | Tăng `NUM_EPOCHS`, kiểm tra dataset format |
| Câu trả lời hallucination | Giảm `TEMPERATURE` xuống 0.3 trong [`app.py`](src/app.py:48) |
| llama-cpp không detect GPU | Cài lại: `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python` |
| Dataset download lỗi | Set `HF_TOKEN` trong file `.env` nếu dataset yêu cầu authentication |

## Dataset

- **Dataset 1:** `WS12-11/laptop` (~1300 mẫu laptop với thông số kỹ thuật)
- **Dataset 2:** `5CD-AI/Vietnamese-Ecommerce-Alpaca` (~69000 mẫu QA thương mại điện tử tiếng Việt)
- **Handcrafted:** 50+ mẫu hội thoại tư vấn laptop thủ công

## License

MIT License
