import streamlit as st
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

# ---- MUST BE FIRST Streamlit command ----
st.set_page_config(page_title="Mental Health AI", layout="centered")

# ---- Setup ----
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)
    return db.as_retriever(search_kwargs={"k": 2})

def load_llm():
    return ChatOpenAI(
        model="openai/gpt-3.5-turbo",  # or any other OpenRouter model
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.7
    )

def build_chain():
    prompt_template = """
    You are a helpful and supportive mental health assistant. Be compassionate and supportive in your answers.
    Answer the question based on the provided context. If you don't know, say so.

    Context:
    {context}

    Question:
    {question}

    Helpful Answer:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    return RetrievalQA.from_chain_type(
        llm=load_llm(),
        chain_type="stuff",
        retriever=load_vectorstore(),
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt}
    )

qa_chain = build_chain()

# ---- UI & CSS ----
def apply_custom_styles():
    st.markdown("""
        <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
        
        /* General Settings */
        .stApp {
            background-color: #0E1117;
            background-image: linear-gradient(180deg, #0E1117 0%, #161B22 100%);
            font-family: 'Inter', sans-serif;
            color: #E6E6E6;
        }
        
        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #161B22;
            border-right: 1px solid #30363D;
        }
        
        /* Chat Container Styling */
        .stChatMessage {
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 12px;
            transition: transform 0.2s ease;
        }
        
        .stChatMessage:hover {
            transform: translateY(-2px);
        }
        
        /* User Message */
        .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
            background-color: #262730;
            border: 1px solid #30363D;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        /* Assistant Message */
        .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
            background: linear-gradient(135deg, #1F242D 0%, #2D333B 100%);
            border: 1px solid #6C5CE7; /* Neon Purple accent */
            box-shadow: 0 4px 12px rgba(108, 92, 231, 0.1);
        }
        
        /* Input Field */
        .stChatInput input {
            background-color: #0D1117 !important;
            color: #E6E6E6 !important;
            border: 1px solid #30363D !important;
            border-radius: 20px !important;
            padding: 12px 16px !important;
        }
        
        .stChatInput input:focus {
            border-color: #6C5CE7 !important;
            box-shadow: 0 0 0 2px rgba(108, 92, 231, 0.2) !important;
        }
        
        /* Header styling */
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            background: -webkit-linear-gradient(45deg, #a29bfe, #6C5CE7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 20px;
            filter: drop-shadow(0 2px 4px rgba(108, 92, 231, 0.3));
        }
        
        .sub-header {
            font-size: 1.1rem;
            color: #8b949e;
            text-align: center;
            margin-bottom: 40px;
            font-weight: 400;
        }
        
        /* Buttons */
        .stButton button {
            background-color: #21262D;
            color: #C9D1D9;
            border: 1px solid #30363D;
            border-radius: 8px;
            transition: all 0.3s ease;
        }
        
        .stButton button:hover {
            background-color: #30363D;
            border-color: #8b949e;
            color: #FFFFFF;
        }
        
        /* Hide default elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)


apply_custom_styles()

# ---- Sidebar ----
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.title("Mental Health AI")
    st.markdown("---")
    st.markdown("**About**")
    st.info(
        "I'm here to listen and provide support based on mental health resources. "
        "Remember, I am an AI, not a doctor. In emergencies, please contact professional help."
    )
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---- Main Content ----
st.markdown('<div class="main-header">🧠 Mental Health Companion</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">A safe space to share your thoughts and feelings.</div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("How are you feeling today?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response_data = qa_chain.invoke({"query": prompt})
                result_text = response_data["result"]
                sources = response_data.get("source_documents", [])
                
                # Format sources nicely
                if sources:
                    result_text += "\n\n**� Referenced Sources:**"
                    for i, doc in enumerate(sources, 1):
                        source_name = doc.metadata.get('source', 'Unknown').split('/')[-1]
                        result_text += f"\n- *{source_name}*"

                st.markdown(result_text)
                st.session_state.messages.append({"role": "assistant", "content": result_text})
            
            except Exception as e:
                error_msg = f"I'm having trouble connecting right now. Please try again. (Error: {str(e)})"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})