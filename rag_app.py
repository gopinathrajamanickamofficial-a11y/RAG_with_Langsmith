
import os
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from langsmith import traceable
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

PDF_FOLDER = Path(__file__).parent / "documents"
FAISS_PATH = Path(__file__).parent / "faiss_index"


@st.cache_resource
def initialize_vector_store():

    # Step 1: LOAD multiple PDF files
    documents = []

    for pdf in PDF_FOLDER.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf))
        documents.extend(loader.load())

    if not documents:
        st.error("No PDF documents found.")
        st.stop()

    # Step 2: SPLIT documents into small chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    # Step 3: EMBED using a free local Hugging Face model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # Step 4: STORE or load the local FAISS vector database
    if FAISS_PATH.exists():
        vector_store = FAISS.load_local(
            str(FAISS_PATH),
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(str(FAISS_PATH))

    return vector_store


# Initialize vector database and OpenAI LLM
vector_store = initialize_vector_store()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


@traceable(name="Document Retrieval", run_type="retriever")
def retrieve_documents(question):

    results = vector_store.similarity_search(question, k=5)

    print(f"\nQuestion: {question}")

    for i, result in enumerate(results):

        print(f"\nResult {i + 1}")
        print(f"Source: {result.metadata.get('source')}")
        print(f"Page: {result.metadata.get('page', 0) + 1}")
        print(f"Content:\n{result.page_content}")
        print("-" * 60)

    return results


@traceable(name="RAG Pipeline", run_type="chain")
def generate_answer(question):

    results = retrieve_documents(question)

    context = "\n\n".join(r.page_content for r in results)

    # Step 6: AUGMENT the question with retrieved context
    prompt = f"""
    Answer the question using only the context below.
    If the answer is not available, say you don't know.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Step 7: GENERATE the answer using OpenAI
    response = llm.invoke(prompt)

    return response.content


# Step 8: Streamlit chatbot interface
st.title("🤖 RAG PDF Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []

sources = set()

for doc in vector_store.docstore._dict.values():
    sources.add(Path(doc.metadata["source"]).name)

st.sidebar.subheader("Indexed Documents")

for source in sorted(sources):
    st.sidebar.write(source)

st.sidebar.metric(
    "Total Indexed Chunks",
    vector_store.index.ntotal
)

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Accept user questions
if question := st.chat_input("Ask a question about your PDFs"):

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            answer = generate_answer(question)
            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
