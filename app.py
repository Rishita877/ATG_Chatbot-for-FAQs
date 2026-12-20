import streamlit as st
from chatbot import FAQChatbot

st.set_page_config(page_title="Support FAQ Assistant", page_icon="💬", layout="centered")

@st.cache_resource
def load_bot() -> FAQChatbot:
    return FAQChatbot("faqs.json", threshold=0.24)

bot = load_bot()

with st.sidebar:
    st.header("Knowledge Base")
    st.write(f"**Total FAQs:** {len(bot.faqs)}")
    st.write("**Topics:** " + ", ".join(bot.get_categories()))
    if st.button("Clear chat"):
        st.session_state.pop("messages", None)
        st.session_state.pop("pending_prompt", None)
        st.rerun()

st.title("Support FAQ Assistant")


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask a question about shipping, returns, billing, or your account.",
            "suggestions": [],
        }
    ]

# Quick-start buttons so reviewers can test immediately
cols = st.columns(2)
for i, q in enumerate(bot.get_sample_questions(4)):
    if cols[i % 2].button(q, use_container_width=True):
        st.session_state.pending_prompt = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for s in msg.get("suggestions", []):
            if st.button(f"Try: {s}", key=f"s_{hash(msg['content'] + s)}"):
                st.session_state.pending_prompt = s
                st.rerun()

typed_prompt = st.chat_input("Type your question...")
prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "suggestions": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = bot.get_response(prompt)
    if result["matched"]:
        reply = (
            f"{result['answer']}\n\n"
            f"**Matched FAQ:** {result['question']}  \n"
            f"**Category:** {result['category']} · **Confidence:** {result['score']:.2f}"
        )
    else:
        reply = f"{result['answer']} (best score: {result['score']:.2f})"

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "suggestions": result["suggestions"]}
    )
    with st.chat_message("assistant"):
        st.markdown(reply)
        for s in result["suggestions"]:
            if st.button(f"Try: {s}", key=f"live_{hash(reply + s)}"):
                st.session_state.pending_prompt = s
                st.rerun()
