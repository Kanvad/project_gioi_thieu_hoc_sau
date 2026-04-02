# scripts/merge_datasets.py
# Phiên bản dành cho 5CD-AI/Vietnamese-Ecommerce-Alpaca

import json
import pandas as pd
import random
from pathlib import Path
from datasets import load_dataset

# ============================================
# CẤU HÌNH
# ============================================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "data"

LAPTOP_CSV = DATA_DIR / "laptop_train.csv"
OUTPUT_JSONL = OUTPUT_DIR / "laptop_dataset_final.jsonl"

SYSTEM_PROMPT = "Bạn là chuyên gia tư vấn bán laptop tại Việt Nam. Hãy hỏi nhu cầu, ngân sách và gợi ý máy phù hợp. Trả lời ngắn gọn, thân thiện, bằng tiếng Việt."

NUM_LAPTOP_SAMPLES = 500
NUM_ALPACA_SAMPLES = 400
NUM_HANDCRAFTED = 50

# ============================================
# 1. XỬ LÝ LAPTOP DATASET (GIỮ NGUYÊN)
# ============================================
def load_laptop_dataset(filepath):
    print(f"Loading laptop dataset...")
    
    try:
        df = pd.read_csv(filepath, encoding='utf-8', on_bad_lines='skip')
    except:
        df = pd.read_csv(filepath, encoding='latin-1', on_bad_lines='skip')
    
    column_mapping = {
        'Company': 'Brand',
        'Product': 'Model',
        'TypeName': 'Type',
        'Cpu': 'CPU',
        'Ram': 'RAM',
        'Price_euros': 'Price'
    }
    
    for old, new in column_mapping.items():
        if old in df.columns:
            df[new] = df[old]
    
    df = df.dropna(subset=['Brand', 'Price'])
    df = df[df['Price'] > 0]
    df['Price_VND'] = (df['Price'] * 27000).astype(int)
    df['Price_Million'] = (df['Price_VND'] / 1000000).round(1)
    
    return df

def generate_laptop_conversations(df, num_samples):
    conversations = []
    
    templates = [
        {
            'question': "Tư vấn laptop {brand} giá khoảng {price} triệu",
            'answer': "Gợi ý: {brand} {model} - CPU {cpu}, RAM {ram}, giá {price} triệu."
        },
        {
            'question': "Có laptop {type} nào dưới {price} triệu không?",
            'answer': "Có! Mình gợi ý {brand} {model} - {cpu}, RAM {ram}, giá {price} triệu."
        },
        {
            'question': "Laptop {brand} RAM {ram} giá bao nhiêu?",
            'answer': "{brand} {model} RAM {ram} hiện giá khoảng {price} triệu."
        },
        {
            'question': "Mình cần laptop để {type}, ngân sách {price} triệu",
            'answer': "Với nhu cầu {type} và ngân sách {price} triệu, {brand} {model} là phù hợp."
        }
    ]
    
    type_mapping = {
        'Ultrabook': 'mỏng nhẹ, văn phòng',
        'Gaming': 'chơi game',
        'Workstation': 'đồ họa, kỹ thuật',
        'Notebook': 'văn phòng, học tập',
        'Laptop': 'đa dụng'
    }
    
    df_sample = df.sample(n=min(num_samples, len(df)), random_state=42)
    
    for idx, row in df_sample.iterrows():
        template = random.choice(templates)
        
        price = row.get('Price_Million', 15)
        laptop_type = type_mapping.get(row.get('Type', 'Laptop'), 'đa dụng')
        brand = row.get('Brand', 'Unknown')
        model = row.get('Model', 'Unknown')
        cpu = row.get('CPU', 'Unknown')
        ram = row.get('RAM', '8GB')
        
        if isinstance(ram, (int, float)):
            ram = f"{int(ram)}GB"
        
        question = template['question'].format(
            brand=brand, model=model, price=price,
            ram=ram, cpu=cpu, type=laptop_type
        )
        
        answer = template['answer'].format(
            brand=brand, model=model, price=price,
            ram=ram, cpu=cpu, type=laptop_type
        )
        
        conv = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ]
        }
        conversations.append(conv)
    
    return conversations

# ============================================
# 2. XỬ LÝ VIETNAMESE-ECOMMERCE-ALPACA (THAY ĐỔI CHÍNH)
# ============================================
def load_alpaca_dataset(num_samples):
    """
    Load Vietnamese-Ecommerce-Alpaca dataset từ Hugging Face
    
    Format Alpaca:
    - instruction: Yêu cầu/hướng dẫn
    - input: Ngữ cảnh đầu vào (có thể trống)
    - output: Câu trả lời mong đợi
    """
    try:
        dataset = load_dataset("5CD-AI/Vietnamese-Ecommerce-Alpaca")
        from datasets import DatasetDict
        if isinstance(dataset, DatasetDict):
            dataset = dataset['train']
    except Exception as e:
        print(f"Warning: {e} - Using fallback")
        return create_fallback_qa(num_samples)
    
    conversations = []
    df = dataset.to_pandas()
    
    # Keywords để lọc câu hỏi liên quan sản phẩm/công nghệ
    tech_keywords = [
        'máy', 'điện', 'công', 'giá', 'mua', 'bán', 'sản phẩm',
        'laptop', 'máy tính', 'thiết bị', 'công nghệ',
        'cấu hình', 'ram', 'cpu', 'màn hình', 'pin', 'bảo hành',
        'shop', 'cửa hàng', 'online', 'giao hàng', 'ship',
        'rẻ', 'đắt', 'khuyến mãi', 'tư vấn', 'hỗ trợ', 'đánh giá',
        'chất lượng', 'tốt', 'đẹp', 'bền'
    ]
    
    # Kết hợp instruction + input làm question
    def combine_instruction_input(row):
        instruction = str(row.get('instruction', '')).strip()
        input_text = str(row.get('input', '')).strip()
        
        if input_text and input_text.lower() != 'none':
            return f"{instruction} {input_text}".strip()
        return instruction
    
    # Lọc theo keywords
    df['question_combined'] = df.apply(combine_instruction_input, axis=1)
    
    df_filtered = df[
        df['question_combined'].astype(str).str.contains('|'.join(tech_keywords), case=False, na=False)
    ]
    
    # Sample
    df_sample = df_filtered.sample(n=min(num_samples, len(df_filtered)), random_state=42)
    
    for idx, row in df_sample.iterrows():
        question = str(row.get('question_combined', '')).strip()
        answer = str(row.get('output', '')).strip()
        
        if len(question) < 5 or len(answer) < 5:
            continue
        
        # Adapt sang context laptop nếu cần
        if 'laptop' not in question.lower() and 'máy tính' not in question.lower():
            if any(kw in question.lower() for kw in ['mua', 'sản phẩm', 'giá', 'tư vấn']):
                answer = answer + " (Áp dụng cho laptop bạn nhé!)"
        
        conv = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ]
        }
        conversations.append(conv)
    
    return conversations

def create_fallback_qa(num_samples):
    """Fallback nếu không load được dataset"""
    conversations = [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Giá laptop bao nhiêu?"},
                {"role": "assistant", "content": "Tùy cấu hình bạn ơi, từ 10-30 triệu đều có option phù hợp."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Mua laptop ở đâu uy tín?"},
                {"role": "assistant", "content": "Bạn nên mua ở cửa hàng chính hãng hoặc website uy tín. Có bảo hành đầy đủ."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Giao hàng bao lâu?"},
                {"role": "assistant", "content": "Nội thành 1-2 ngày, ngoại tỉnh 3-5 ngày bạn nhé."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Có khuyến mãi không?"},
                {"role": "assistant", "content": "Hiện có chương trình giảm giá 5-10% cho sinh viên. Bạn có thể áp dụng."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Đổi trả như thế nào?"},
                {"role": "assistant", "content": "Đổi trả trong 7 ngày nếu có lỗi từ nhà sản xuất. Bạn giữ hóa đơn nhé."}
            ]
        }
    ]
    
    while len(conversations) < num_samples:
        conversations.append(conversations[len(conversations) % len(conversations)])
    
    return conversations

# ============================================
# 3. HỘI THOẠI THỦ CÔNG
# ============================================
def create_handcrafted_conversations():
    conversations = [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Chào bạn, mình cần tư vấn mua laptop"},
                {"role": "assistant", "content": "Chào bạn! Mình có thể giúp gì cho bạn? Bạn cần laptop để làm gì và ngân sách khoảng bao nhiêu ạ?"}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Sinh viên nên mua laptop gì?"},
                {"role": "assistant", "content": "Sinh viên cần máy bền, pin tốt, giá hợp lý 10-15 triệu. Gợi ý: Acer Aspire 5, Lenovo IdeaPad 3."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Laptop gaming dưới 20 triệu có không?"},
                {"role": "assistant", "content": "Có bạn! Asus TUF F15 RTX 3050 khoảng 18tr, Lenovo IdeaPad Gaming 3 khoảng 17.5tr."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "MacBook có đáng mua không?"},
                {"role": "assistant", "content": "MacBook đáng mua nếu bạn làm văn phòng, code, design. Nhưng không chơi game được."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Đắt quá, có option rẻ hơn không?"},
                {"role": "assistant", "content": "Mình hiểu! Có option rẻ hơn: Acer Aspire 3 khoảng 12tr, HP 15s khoảng 11tr."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Bảo hành laptop bao lâu?"},
                {"role": "assistant", "content": "Hầu hết laptop chính hãng bảo hành 24 tháng. Một số dòng cao cấp có 36 tháng."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Nên mua online hay ở cửa hàng?"},
                {"role": "assistant", "content": "Mua ở cửa hàng được trải nghiệm thực tế. Online giá rẻ hơn 5-10% nhưng cần kiểm tra kỹ."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Cảm ơn, mình sẽ suy nghĩ thêm"},
                {"role": "assistant", "content": "Dạ không sao! Bạn cứ suy nghĩ kỹ, cần gì inbox mình nhé."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "RAM 8GB có đủ dùng không?"},
                {"role": "assistant", "content": "RAM 8GB đủ cho văn phòng, học tập. Nếu làm đồ họa, code nặng thì nên 16GB."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "SSD hay HDD tốt hơn?"},
                {"role": "assistant", "content": "SSD nhanh hơn HDD nhiều lần. Hiện hầu hết laptop mới đều dùng SSD."}
            ]
        }
    ]
    
    while len(conversations) < NUM_HANDCRAFTED:
        conversations.append(conversations[len(conversations) % 10])
    
    return conversations

# ============================================
# 4. GHÉP VÀ XUẤT
# ============================================
def merge_and_save(all_conversations, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for conv in all_conversations:
            f.write(json.dumps(conv, ensure_ascii=False) + '\n')
    
    print(f"\n[OK] Saved {len(all_conversations)} conversations to {output_path}")

def verify_dataset(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    errors = 0
    for i, line in enumerate(lines[:10]):
        try:
            data = json.loads(line)
            assert 'messages' in data
            assert len(data['messages']) >= 2
        except Exception:
            errors += 1
    
    return errors == 0

# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    print("Building dataset...")
    
    laptop_df = load_laptop_dataset(LAPTOP_CSV)
    laptop_convs = generate_laptop_conversations(laptop_df, NUM_LAPTOP_SAMPLES)
    alpaca_convs = load_alpaca_dataset(NUM_ALPACA_SAMPLES)
    handcrafted_convs = create_handcrafted_conversations()
    
    all_conversations = laptop_convs + alpaca_convs + handcrafted_convs
    merge_and_save(all_conversations, OUTPUT_JSONL)
    verify_dataset(OUTPUT_JSONL)
    
    print("Done!")