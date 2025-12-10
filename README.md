# 🧠 Mental Health Chatbot RAG

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0-red)
![LangChain](https://img.shields.io/badge/LangChain-0.2.16-green)
![License](https://img.shields.io/badge/License-MIT-purple)

A compassionate, AI-powered mental health assistant

## 💻UI -<img width="1911" height="895" alt="Screenshot 2025-12-10 182514" src="https://github.com/user-attachments/assets/8e56b0fa-77cb-459c-b201-efeda838c3c8" />

Designed to provide supportive and context-aware responses. Built using **Retrieval-Augmented Generation (RAG)**, this application combines the conversational capabilities of LLMs with a curated knowledge base of mental health documents.

## ✨ Key Features
-   **🤖 RAG Architecture**: Accurately answers questions by retrieving context from local PDF documents (e.g., mental health guides, articles).
-   **🎨 Premium UI**: A modern, dark-themed interface built with Streamlit, featuring glassmorphism, neon accents, and responsive animations.
-   **🧠 Context Awareness**: Maintains conversation history to enable natural, multi-turn dialogue.
-   **🔒 Privacy-First**: Run the application locally with your own API keys.
-   **📚 Citation**: usage of source documents is transparently cited in the response.

---

## 🛠️ Technology Stack
-   **Frontend**: [Streamlit](https://streamlit.io/) (with custom CSS injection for advanced styling)
-   **Framework**: [LangChain](https://www.langchain.com/) (Chain building, Document Loading)
-   **Vector Store**: [FAISS](https://github.com/facebookresearch/faiss) (Efficient similarity search)
-   **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
-   **LLM Provider**: OpenAI / OpenRouter (Configurable, defaults to `gpt-3.5-turbo`)

---

## ⚙️ How It Works (Architecture)
1.  **Ingestion**: The `create_mem_for_llm.py` script loads PDF documents from the `data/` directory.
2.  **Chunking**: Documents are split into smaller, manageable text chunks.
3.  **Embedding**: Text chunks are converted into numerical vectors using HuggingFace embeddings.
4.  **Storage**: Vectors are saved locally in a FAISS index (`vectorstore/`).
5.  **Retrieval**: When a user asks a question, the system finds the most relevant chunks from the store.
6.  **Generation**: The LLM generates a response using the retrieved context + the user's query.

---

## 🚀 Getting Started

### Prerequisites
-   Python 3.8 or higher installed.
-   An API Key from [OpenRouter](https://openrouter.ai/) or OpenAI.

### Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/yourusername/mental-health-chatbot.git
    cd mental-health-chatbot
    ```

2.  **Create a Virtual Environment**
    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate

    # macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set Up Environment Variables**
    Create a `.env` file in the root directory:
    ```env
    OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxx
    ```

### Running the App

1.  **Prepare the Knowledge Base**
    Place your PDF documents in the `data/` folder. Then run:
    ```bash
    python create_mem_for_llm.py
    ```
    *You should see "Vector store created and saved locally."*

2.  **Start the Chatbot**
    ```bash
    streamlit run main.py
    ```

---

## 🎨 Customization

### Changing the Model
Open `main.py` and locate the `load_llm` function. You can change the model string to any supported model:
```python
def load_llm():
    return ChatOpenAI(
        model="openai/gpt-4o",  # <--- Change this line
        ...
    )
```

### Modifying the UI
The UI styles are defined in the `apply_custom_styles()` function in `main.py`. You can edit the CSS strings to change colors, fonts, or shapes.

---

## ❓ Troubleshooting

**Q: I get a `KeyError: '__fields_set__'` error.**
A: This usually happens due to a mismatch between Pydantic versions. Re-running `python create_mem_for_llm.py` to recreate the vector store with your current environment usually fixes this.

**Q: I see a 404 Error relating to the Model.**
A: The specific model alias might be deprecated or unavailable on OpenRouter. Try switching to a standard model like `openai/gpt-3.5-turbo` or `meta-llama/llama-3-8b-instruct`.

**Q: My PDF isn't being read.**
A: Ensure the PDF is placed inside the `data/` folder and that it contains selectable text (not just scanned images).

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
