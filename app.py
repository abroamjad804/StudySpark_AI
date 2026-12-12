import os
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables from .env (local) or Streamlit Secrets (cloud)
load_dotenv(override=True)
API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

if not API_KEY:
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            API_KEY = st.secrets["GOOGLE_API_KEY"].strip()
    except Exception:
        pass

# Load logo if available
logo_image = Image.open("logo.png") if os.path.exists("logo.png") else "🎓"

# Page Configuration
st.set_page_config(
    page_title="StudySpark AI",
    page_icon=logo_image,
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0;
        background: linear-gradient(90deg, #312e81, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-top: 0.2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Clean Sidebar
with st.sidebar:
    if os.path.exists("logo.png"):
        st.image("logo.png", width=80)
    st.title("StudySpark AI")
    st.caption("Your instant AI study companion")
    st.divider()

    answer_style = st.selectbox(
        "Explanation Style",
        [
            "Clear & Concise",
            "Step-by-Step Breakdown",
            "Explain Like I'm 12",
            "Exam Revision Notes"
        ]
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Header Section
col1, col2 = st.columns([1, 5], vertical_alignment="center")
with col1:
    if os.path.exists("logo.png"):
        st.image("logo.png", width=85)
    else:
        st.markdown("# 🎓")
with col2:
    st.markdown('<p class="header-title">StudySpark AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-subtitle">Ask any question—get clear, instant answers for your studies.</p>', unsafe_allow_html=True)

st.divider()

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Previous Q&A
for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    avatar = "🧑‍🎓" if role == "user" else (logo_image if os.path.exists("logo.png") else "✨")
    with st.chat_message(role, avatar=avatar):
        st.markdown(message.content)

# Helper to extract clean text from Gemini chunks
def stream_clean_text(chain, inputs):
    for chunk in chain.stream(inputs):
        content = chunk.content
        if isinstance(content, str):
            if content:
                yield content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_part = block.get("text", "")
                    if text_part:
                        yield text_part
                elif isinstance(block, str):
                    yield block

# LangChain + Gemini Setup
def get_chain(style: str):
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3,
        google_api_key=API_KEY
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are StudySpark AI, a helpful, accurate, and encouraging AI tutor for students. "
            f"Adapt your response style to: {style}. "
            "Use bullet points, bold key terms, and clean formatting so students can learn quickly. "
            "If the question involves math or code, show the steps clearly."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    return prompt | llm

# Single Search / Ask Field
user_query = st.chat_input("Ask anything... (e.g., 'Explain photosynthesis' or 'How do Python decorators work?')")

if user_query:
    if not API_KEY:
        st.error("API Key missing! Please add GOOGLE_API_KEY in `.env` (local) or Streamlit Secrets (cloud).")
        st.stop()

    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_query)

    assistant_avatar = logo_image if os.path.exists("logo.png") else "✨"
    with st.chat_message("assistant", avatar=assistant_avatar):
        try:
            chain = get_chain(answer_style)
            clean_stream = stream_clean_text(chain, {
                "chat_history": st.session_state.messages,
                "question": user_query
            })
            full_response = st.write_stream(clean_stream)

            final_text = "".join(full_response) if isinstance(full_response, list) else str(full_response)
            st.session_state.messages.append(HumanMessage(content=user_query))
            st.session_state.messages.append(AIMessage(content=final_text))
        except Exception as e:
            st.error(f"Something went wrong: {e}")