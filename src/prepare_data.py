import os
import importlib
from pathlib import Path
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError


def try_load_dotenv():
    try:
        dotenv_module = importlib.import_module("dotenv")
        dotenv_module.load_dotenv()
    except Exception:
        pass


def save_dataset_splits_to_csv(dataset_dict, output_prefix):
    saved_files = []
    for split_name, split_dataset in dataset_dict.items():
        output_path = f"data/{output_prefix}_{split_name}.csv"
        split_dataset.to_csv(output_path)
        saved_files.append(output_path)
    return saved_files


def download_datasets():
    try_load_dotenv()
    os.makedirs("data", exist_ok=True)
    
    print("Downloading laptop dataset...")
    try:
        laptop_ds = load_dataset("WS12-11/laptop")
        laptop_files = save_dataset_splits_to_csv(laptop_ds, "laptop")
        print(f"Done: {laptop_files}")
    except Exception as e:
        print(f"Warning: {e}")
        local_candidates = list(Path("data").glob("laptop*.csv"))
        if local_candidates:
            print(f"Using local: {[str(p) for p in local_candidates]}")
        else:
            print("No local laptop CSV found.")
    
    print("Downloading Vietnamese QA dataset...")
    qa_dataset_name = "5CD-AI/Vietnamese-Ecommerce-Alpaca"
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

    try:
        if hf_token:
            vietnamese_ds = load_dataset(qa_dataset_name, token=hf_token)
        else:
            vietnamese_ds = load_dataset(qa_dataset_name)

        if hasattr(vietnamese_ds, 'train'):
            vietnamese_files = save_dataset_splits_to_csv(vietnamese_ds, "vietnamese_customer_support_qa")
        else:
            from datasets import Dataset
            if isinstance(vietnamese_ds, Dataset):
                vietnamese_ds.to_csv("data/vietnamese_customer_support_qa.csv")
                vietnamese_files = ["data/vietnamese_customer_support_qa.csv"]
            else:
                vietnamese_files = []
        print(f"Done: {vietnamese_files}")
    except DatasetNotFoundError:
        print("Warning: Dataset requires HF_TOKEN. Set HF_TOKEN in .env")
        vietnamese_files = []
    except Exception as e:
        print(f"Warning: {e}")
        vietnamese_files = []


if __name__ == "__main__":
    download_datasets()
