import streamlit as st
from llama_cpp import Llama
import os

st.set_page_config(page_title="Chatbot tư vấn laptop", page_icon="💻")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "llm" not in st.session_state:
    # model_path = "outputs/gguf/model-q4_k_m.gguf"
    model_path = "models/qwen15b/qwen2.5-1.5b-instruct.Q4_K_M.gguf"
    if os.path.exists(model_path):
        st.session_state.llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1,
            n_ctx=2048,
            n_threads=4,
            verbose=True,
        )
    else:
        st.session_state.llm = None

st.title("💻 Chatbot tư vấn laptop")
st.markdown("Chuyên gia tư vấn laptop tại Việt Nam")

st.divider()

# Nút xóa chat (cố định trong sidebar)
with st.sidebar:
    st.markdown("### ⚙️ Tùy chỉnh")
    if st.button("🔄 Xóa chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

def generate_response(prompt):
    if st.session_state.llm is None:
        return "Model chưa được tải. Vui lòng chạy convert_to_gguf.py trước."
    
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
    messages.append({"role": "user", "content": prompt})
    
    output = st.session_state.llm.create_chat_completion(
        messages=messages,
        temperature=0.65,
        max_tokens=512
    )
    return output["choices"][0]["message"]["content"]

# Container cho chat messages (scrollable)
messages_container = st.container()

with messages_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # Hiển thị tin nhắn chào mừng nếu đây là lần đầu
    if len(st.session_state.messages) == 0:
        with st.chat_message("assistant"):
            st.markdown("👋 Xin chào! Tôi là chuyên gia tư vấn laptop. Hôm nay tôi có thể giúp bạn tìm kiếm chiếc laptop phù hợp nào không?")

if prompt := st.chat_input("Nhập tin nhắn..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Đang trả lời..."):
            response = generate_response(prompt)
        message_placeholder.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})
