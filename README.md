# 💡 Insights Tool

Insights Tool is a Streamlit-based Retrieval-Augmented Generation (RAG) application. It lets users load content from website URLs, store the extracted content in a local Chroma vector database, and ask questions about that content using a Groq-hosted language model.

The application displays the generated answer and the source URLs returned with the retrieved documents.

## Features

- Accepts up to three website URLs through the Streamlit sidebar.
- Extracts website content using LangChain's `UnstructuredURLLoader`.
- Splits extracted content into smaller text chunks.
- Creates embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Stores document chunks in a persistent local Chroma collection.
- Retrieves the four most relevant chunks for a user's question.
- Generates answers using Groq's `openai/gpt-oss-120b` model.
- Displays source URLs alongside generated answers when available.
- Uses a context-grounded prompt to prevent unsupported answers.

## Technology Stack

- Python
- Streamlit
- LangChain
- Groq LLM
- Hugging Face Sentence Transformers
- ChromaDB
- Unstructured URL Loader
- python-dotenv

## Project Structure

```text
Insights-Tool/
├── main.py
├── rag.py
├── .env
└── resources/
    └── vectorstore/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install streamlit python-dotenv langchain-community langchain-huggingface langchain-text-splitters langchain-groq langchain-chroma sentence-transformers unstructured
```

### 4. Configure the Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your actual Groq API key.

Do not upload your `.env` file to GitHub.

## Run the Application

Execute the following command:

```bash
streamlit run main.py
```

## How to Use

1. Open the application in your browser.
2. Enter up to three website URLs in the sidebar.
3. Click **Process URLs**.
4. Wait until website processing is completed.
5. Enter your question in the Ask Your Question section.
6. Click **Submit**.
7. Review the generated answer and source URLs.

## RAG Workflow

1. Website URL input.
2. Website content extraction.
3. Document splitting into chunks.
4. Text embedding generation.
5. ChromaDB vector storage.
6. Similarity-based document retrieval.
7. Groq LLM answer generation.
8. Display answer and sources.

## Model Configuration

| Component | Configuration |
|---|---|
| LLM | openai/gpt-oss-120b |
| Provider | Groq |
| Temperature | 0.2 |
| Maximum Tokens | 1500 |
| Reasoning Effort | Low |
| Embedding Model | all-MiniLM-L6-v2 |
| Chunk Size | 1000 |
| Chunk Overlap | 150 |
| Vector Database | ChromaDB |
| Retrieval Count | 4 |

## Important Notes

- Processing a new set of URLs resets the existing Chroma collection before storing the new document chunks.
- The application instructs the LLM to answer using only the retrieved context.
- If relevant information is unavailable, the model is instructed to say that it does not have enough information.
- Website content extraction depends on the accessibility of the target websites.
- The vector database is stored locally under `resources/vectorstore/`.

## Troubleshooting

**GROQ_API_KEY is missing**

Verify that the `.env` file exists in the project root and contains the correct API key.

**Website content extraction failed**

Check whether the URL is correct and accessible. Some websites restrict automated content extraction.

**No relevant information found**

Ensure that URLs were processed successfully and that your question relates to the uploaded website content.

## License

No license information was provided in the project source files. Add a LICENSE file if you plan to distribute the project.
