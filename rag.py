
# Retrieval Augmented Generation (RAG)

import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Load environment variables
load_dotenv()

# Check API key
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is missing. Check your .env file.")


# Constants
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"

COLLECTION_NAME = "Insights_Tool"


# Global variables
llm = None
vector_store = None


# Initialize LLM and Vector Database
def initialize_components():

    global llm, vector_store

    # Initialize Groq LLM
    if llm is None:

        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            max_tokens=1500,
            reasoning_effort="low",
            reasoning_format="hidden",
            max_retries=2
        )

    # Initialize ChromaDB
    if vector_store is None:

        VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True}
        )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(VECTORSTORE_DIR)
        )


# Process website URLs and store documents
def process_urls(urls):

    if not urls:
        raise ValueError("Please provide at least one URL.")

    urls = [url.strip() for url in urls if url and url.strip()]

    if not urls:
        raise ValueError("No valid URLs provided.")

    yield "Initializing components...✅"

    initialize_components()

    # Load website content
    yield "Loading website data...✅"

    loader = UnstructuredURLLoader(urls=urls)

    data = loader.load()
    print("Total documents loaded:", len(data))

    for i, doc in enumerate(data):
        print(f"\nDocument {i + 1}")
        print("Source:", doc.metadata.get("source"))
        print("Content length:", len(doc.page_content))
        print("Content preview:")
        print(doc.page_content[:1000])

    # Remove empty documents
    data = [
        doc for doc in data
        if doc.page_content and doc.page_content.strip()
    ]

    if not data:
        raise RuntimeError(
            "No website content could be extracted from the URLs."
        )

    print("Loaded documents:", len(data))

    # Split documents into smaller chunks
    yield "Splitting documents into chunks...✅"

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    docs = text_splitter.split_documents(data)

    if not docs:
        raise RuntimeError("No document chunks were created.")

    print("Total chunks:", len(docs))

    # Reset previous collection only after successful loading
    yield "Resetting previous vector database...✅"

    vector_store.reset_collection()

    # Generate unique IDs
    uuids = [str(uuid4()) for _ in docs]

    # Add documents to ChromaDB
    yield "Adding documents to ChromaDB...✅"

    vector_store.add_documents(
        documents=docs,
        ids=uuids
    )

    yield f"Successfully stored {len(docs)} chunks! ✅"


# Custom RAG prompt
rag_prompt = ChatPromptTemplate.from_messages([

    ("system", """
    You are an Insights Tool Assistant.

    Answer the user's question using ONLY the
    information provided in the retrieved context.

    Follow these instructions:

    1. Give accurate and relevant answers.
    2. Use simple and understandable English.
    3. Include important numbers, dates and locations.
    4. Explain technical terms in simple language.
    5. Do not invent facts or information.
    6. If information is not available in the context,
       say: "I don't have enough information to answer."
    7. If different documents contain conflicting figures,
       clearly mention the differences.
    8. Do not treat information outside the context
       as verified facts.

    Retrieved Context:
    {context}
    """),

    ("human", """
    User Question:
    {question}

    Please provide a clear and structured answer.
    """)
])


# Generate answer using LLM and retrieved documents
def generate_answer(query):

    if not query or not query.strip():
        raise ValueError("Please enter a question.")

    # Ensure components are initialized
    initialize_components()

    # Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    print("Retrieved documents:", len(docs))

    if not docs:
        return (
            "I couldn't find relevant information in the "
            "processed documents.",
            ""
        )

    # Prepare context
    context_parts = []

    sources = []

    for doc in docs:

        source = (
            doc.metadata.get("source")
            or doc.metadata.get("url")
            or "Source not available"
        )

        context_parts.append(
            f"Source: {source}\n"
            f"Content: {doc.page_content}"
        )

        if source != "Source not available" and source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    # Create LLM generation chain
    answer_chain = (
        rag_prompt
        | llm
        | StrOutputParser()
    )

    # Generate final answer
    answer = answer_chain.invoke({

        "context": context,
        "question": query

    })

    return answer, "\n".join(sources)


# Main function for standalone testing
if __name__ == "__main__":

    urls = [
        "https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html",

        "https://www.cnbc.com/2024/12/20/why-mortgage-rates-jumped-despite-fed-interest-rate-cut.html"
    ]

    # IMPORTANT: Iterate over the generator
    for status in process_urls(urls):
        print(status)

    query = "What was the 30-year fixed mortgage rate and on what date?"

    answer, sources = generate_answer(query)

    print("\nAnswer:")
    print(answer)

    print("\nSources:")
    print(sources)