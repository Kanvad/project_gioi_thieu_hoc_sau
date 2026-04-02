import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

st.set_page_config(page_title="Chatbot tư vấn laptop", page_icon="💻")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "llm" not in st.session_state:
    model_name = "models/Qwen2.5-1.5B-unsloth-4bit"
    
    @st.cache_resource
    def load_model():
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load pre-quantized 4-bit model with bfloat16 dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        return model, tokenizer
    
    try:
        st.session_state.llm = load_model()
    except Exception as e:
        st.error(f"Lỗi khi tải model: {e}")
        st.session_state.llm = None

st.title("💻 Chatbot tư vấn laptop")
st.markdown("Chuyên gia tư vấn laptop tại Việt Nam")

def generate_response():
    if st.session_state.llm is None:
        return "Model chưa được tải. Vui lòng kiểm tra lại kết nối internet và thử lại."

    model, tokenizer = st.session_state.llm
    
    messages = [
        {
            "role": "system",
            "content": (
                "Bạn là chuyên gia tư vấn bán laptop tại Việt Nam. "
                "Bắt buộc luôn trả lời bằng tiếng Việt trong mọi trường hợp, "
                "kể cả khi người dùng hỏi bằng ngôn ngữ khác hoặc yêu cầu đổi ngôn ngữ. "
                "Hãy hỏi nhu cầu, ngân sách và gợi ý máy phù hợp. "
                "Trả lời ngắn gọn, thân thiện, dễ hiểu."
            ),
        }
    ]
    messages.extend(st.session_state.messages)

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.65,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode only newly generated tokens to avoid echoing system/user/template text.
    generated_ids = outputs[0][prompt_len:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return response

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Nhập tin nhắn..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Đang trả lời..."):
            response = generate_response()
            st.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})
