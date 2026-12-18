## 🤖 RAG PDF Chatbot

**** A Retrieval-Augmented Generation (RAG) chatbot that enables users to ask natural-language questions about multiple PDF documents. The application retrieves relevant document content using a local FAISS vector database and generates context-grounded answers using OpenAI's GPT-4o-mini model.

**** The application uses LangChain for RAG components, Hugging Face for local embeddings, Streamlit for the chatbot interface, and LangSmith for tracing and observability.

## 1. Problem Statement

Searching through multiple large PDF documents manually is time-consuming. Traditional keyword searches may also miss relevant information when the question uses different terminology from the documents.

This project demonstrates how RAG can combine semantic search with a large language model to provide answers based on a collection of PDF documents without fine-tuning the model.

## 2. Key Features

- Load multiple PDF documents from a local directory.
- Split documents into overlapping text chunks.
- Generate embeddings locally using a Hugging Face sentence-transformer model.
- Store and retrieve embeddings using FAISS.
- Retrieve the five most similar chunks for each question.
- Generate context-grounded answers using GPT-4o-mini.
- Provide an interactive Streamlit chatbot interface.
- Display indexed document names and total chunk count.
- Maintain chat history during the Streamlit session and support clearing it.
- Trace document retrieval and answer generation using LangSmith.
- Print retrieved content, source filenames, and page numbers to the terminal for debugging.

## 3. Solution Architecture

```mermaid
flowchart TD
    A[PDF Documents] --> B[PyPDFLoader]
    B --> C[Recursive Character Text Splitter]
    C --> D[Hugging Face Embeddings]
    D --> E[(Local FAISS Vector Store)]
    F[User Question - Streamlit] --> G[Similarity Search]
    E --> G
    G --> H[Top 5 Relevant Chunks]
    H --> I[Context and Question Prompt]
    F --> I
    I --> J[OpenAI GPT-4o-mini]
    J --> K[Answer - Streamlit]
    G -. Retrieval Trace .-> L[LangSmith]
    J -. Generation Trace .-> L
```

The ingestion pipeline creates a persistent vector index on the first run. Subsequent runs reuse the saved index when it exists. The query pipeline searches that index and sends the retrieved text along with the question to OpenAI.

## 4. Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application development |
| LangChain | Document loading, splitting, retrieval and LLM integration |
| PyPDF | PDF text extraction |
| Hugging Face | Local embedding model |
| Sentence Transformers | Text-to-vector conversion |
| FAISS | Local vector storage and similarity search |
| OpenAI GPT-4o-mini | Answer generation |
| Streamlit | Interactive chatbot UI |
| LangSmith | Pipeline tracing and observability |
| python-dotenv | Environment variable management |

## 5. Project Structure

```text
RAG_App/
├── rag_app.py           # Main Python application
├── README.md            # Project documentation
├── requirements.txt     # Dependency list (create using the list below)
├── .env                 # API keys and configuration
├── .gitignore           # Files excluded from version control
├── documents/           # Input PDF files
│   ├── document1.pdf
│   └── document2.pdf
└── faiss_index/         # Automatically generated local index
    ├── index.faiss
    └── index.pkl
```

## 6. Prerequisites and Installation

- Python 3.11 or 3.12 is a suggested starting point, subject to dependency compatibility.
- An OpenAI API key with API access and billing configured.
- A LangSmith API key (optional, for tracing).
- Internet access for initial embedding model download and OpenAI API calls.

### Step 1: Create a virtual environment

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of the `source` command.

### Step 2: Install dependencies

Create a `requirements.txt` file containing:

```text
streamlit
python-dotenv
langsmith
langchain-core
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-openai
sentence-transformers
faiss-cpu
pypdf
```

Install the packages together in the virtual environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The dependency list is intentionally unpinned because the supplied code does not specify tested package versions. After verifying the application works, capture the environment with `python -m pip freeze > requirements-lock.txt` for reproducibility.

### Step 3: Configure environment variables

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your-openai-api-key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=rag-pdf-chatbot
```

Obtain API keys from [OpenAI Platform](https://platform.openai.com/api-keys) and [LangSmith](https://smith.langchain.com/).

If tracing is not required, set `LANGSMITH_TRACING=false` and omit the LangSmith API key.

Never commit API keys to GitHub. A suggested `.gitignore` is:

```gitignore
.env
.venv/
__pycache__/
*.pyc
faiss_index/
documents/
```

The documents directory is excluded by default to protect potentially confidential PDFs.

### Step 4: Add PDF documents

```bash
mkdir -p documents
```

Copy your PDFs into the `documents/` directory. The application loads files matching `*.pdf` directly in that directory; nested folders are not searched.

### Step 5: Run the application

Save the supplied Python code as `rag_app.py`, then execute:

```bash
python -m streamlit run rag_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser, or use the URL printed by Streamlit.

## 7. How the RAG Pipeline Works

| Stage | Implementation | Description |
| --- | --- | --- |
| Load | `PyPDFLoader` | Extracts text and page metadata from PDFs. |
| Split | `RecursiveCharacterTextSplitter` | Creates chunks of up to 1,000 characters with a target overlap of 200 characters. |
| Embed | `HuggingFaceEmbeddings` | Converts text into semantic vectors locally on the CPU. |
| Store | `FAISS.from_documents()` | Builds and saves the local vector index. |
| Retrieve | `similarity_search(question, k=5)` | Retrieves up to five similar chunks. |
| Augment | Prompt construction | Combines retrieved context and the user's question. |
| Generate | `ChatOpenAI.invoke()` | Generates an answer from the supplied context. |
| Display | Streamlit | Displays the response and session chat history. |
| Observe | LangSmith | Traces retrieval and generation when enabled. |

### Model Configuration

| Parameter | Value |
| --- | --- |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding device | CPU |
| Embedding dimensions | 384 |
| Vector database | FAISS |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Retrieval count (k) | 5 |
| LLM | `gpt-4o-mini` |
| Temperature | 0 |

## 8. Major Functions

| Function | Responsibility |
| --- | --- |
| `initialize_vector_store()` | Loads PDFs, splits text, initializes embeddings and creates or loads the FAISS index. Cached using `st.cache_resource`. |
| `retrieve_documents(question)` | Performs similarity search and prints retrieved text, source and page details. Traced as `Document Retrieval`. |
| `generate_answer(question)` | Builds the context-grounded prompt, invokes OpenAI and returns the answer. Traced as `RAG Pipeline`. |

## 9. Using the Chatbot

1. Start the Streamlit application.
2. Confirm that the expected PDFs appear under **Indexed Documents** in the sidebar.
3. Verify that **Total Indexed Chunks** is greater than zero.
4. Enter a question related to the indexed documents.
5. Review the generated answer and ask additional standalone questions.
6. Use **Clear Chat** to reset the displayed conversation.

### Example Questions

Depending on the PDFs loaded, try questions such as:

- What is the primary objective of the Mars Exploration Rover mission?
- What is the average distance between Earth and the Moon?
- What is the difference between plant and animal cells?
- What are the main findings described in this document?

These are illustrative test questions, not verified outputs. Answers depend on the actual indexed content.

## 10. LangSmith Monitoring

Open [LangSmith](https://smith.langchain.com/) and select the project configured in `.env`.

The application uses the `@traceable` decorator to monitor:

- **Document Retrieval:** question, retrieved chunks and retrieval duration.
- **RAG Pipeline:** pipeline inputs, generated output and execution duration.
- **LLM calls:** model activity and available token or cost metadata, depending on integration and tracing configuration.

LangSmith helps identify whether incorrect answers originate from document retrieval or answer generation.

## 11. Updating the PDF Index

**Important:** The current implementation does not automatically rebuild the FAISS index when PDFs are added, modified or removed. Streamlit also caches the vector store in memory.

To rebuild the index on macOS or Linux, stop Streamlit with `Ctrl+C`, then run the following from the project root:

```bash
rm -rf ./faiss_index
python -m streamlit run rag_app.py
```

This deletes the generated index, not the source PDFs. On Windows, delete the `faiss_index` directory using File Explorer before restarting.

Rebuild the index whenever the document collection, embedding model or chunking configuration changes. The **Clear Chat** button does not clear or rebuild the vector index.

