# Advanced RAG – JD/Resume Q&A System

An Advanced Retrieval-Augmented Generation (RAG) application that analyzes resumes and job descriptions, retrieves relevant information, and answers questions about candidate skills, experience, and job suitability.

The system combines **FAISS vector search, BM25 keyword search, Hybrid Retrieval, Reciprocal Rank Fusion (RRF), and Large Language Models (LLMs)** to provide context-aware answers.

## Key Features

- **Multiple document formats:** Supports TXT, PDF, and DOCX files.
- **Document ingestion:** Loads resumes and job descriptions from separate folders.
- **Multiple chunking strategies:** Fixed-size, structural, and semantic chunking.
- **Dense retrieval:** Uses FAISS for semantic similarity search.
- **Sparse retrieval:** Uses BM25 for keyword-based search.
- **Hybrid retrieval:** Combines dense and keyword retrieval.
- **Reciprocal Rank Fusion (RRF):** Merges results from multiple retrieval methods.
- **Metadata filtering:** Filters retrieved results using document type, candidate name, source, and job title.
- **LLM-based answer generation:** Uses Groq-powered language models to generate answers from retrieved context.
- **Interactive interface:** Uses Streamlit for asking questions and viewing retrieved results.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM integration |
| Streamlit | User interface |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Sentence Transformers | Text embeddings |
| Groq | LLM inference |
| NumPy | Numerical operations |
| PyPDF | PDF document processing |
| python-docx | DOCX document processing |
| python-dotenv | Environment variable management |

## Project Architecture

```text
advanced-rag-jd-resume/
│
├── data/
│   ├── resumes/
│   └── job_descriptions/
│
├── storage/
│   └── .gitkeep
│
├── src/
│   └── rag_assesment/
│       ├── __init__.py
│       ├── config.py
│       ├── ingestion.py
│       ├── chunking.py
│       ├── retriever.py
│       ├── rrf.py
│       ├── generator.py
│       └── pipeline.py
│
├── app.py
├── build_index.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## How It Works

### 1. Document Ingestion

The application reads resumes and job descriptions from their respective folders.

Supported formats:
- `.txt`
- `.pdf`
- `.docx`

Document metadata, such as source name, document type, candidate name, and job title, is also stored.

### 2. Document Chunking

Documents are divided into smaller chunks to improve retrieval.

Three chunking strategies are supported:

- **Fixed Chunking:** Splits documents into chunks of a fixed size.
- **Structural Chunking:** Splits documents based on their structure.
- **Semantic Chunking:** Splits documents based on semantic similarity.

### 3. Embedding Generation

Sentence Transformers converts text chunks into numerical vector representations.

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

### 4. Dense Retrieval – FAISS

FAISS searches for semantically similar chunks using vector similarity.

### 5. Sparse Retrieval – BM25

BM25 retrieves relevant chunks based on keyword matching.

### 6. Hybrid Retrieval – RRF

The system combines FAISS and BM25 rankings using Reciprocal Rank Fusion.

This helps retrieve information based on both semantic meaning and keyword relevance.

### 7. Metadata Filtering

Retrieved results can be filtered using metadata such as:

- Document type
- Candidate name
- Source filename
- Job title

### 8. Answer Generation

The retrieved chunks are passed as context to a Groq language model.

The LLM generates answers using the retrieved information, helping with questions such as:

- Which candidate has experience in Python and Machine Learning?
- Which candidate is the best match for a GenAI internship?
- Compare two candidates based on a job description.
- Which candidates have experience with RAG and LangChain?
- Does a candidate meet the requirements of a particular job?

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/advanced-rag-jd-resume.git
cd advanced-rag-jd-resume
```

### 2. Create a Virtual Environment

Using Python:

```bash
python -m venv myenv
```

Activate it on Windows PowerShell:

```powershell
.\myenv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add your Groq API key and model configuration:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Never share or commit your actual API key.

### 5. Add Documents

Place resume files inside:

```text
data/resumes/
```

Place job description files inside:

```text
data/job_descriptions/
```

### 6. Build the Vector Index

Set the Python source path in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

Build the index using fixed chunking:

```bash
python build_index.py --chunking fixed
```

You can also select other chunking strategies:

```bash
python build_index.py --chunking structural
```

```bash
python build_index.py --chunking semantic
```

The generated FAISS index and supporting files are stored in the `storage/` directory.

### 7. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to use the application.

## Example Questions

1. Which candidate has experience with Python and Machine Learning?
2. Which candidate is the best match for the GenAI / RAG Intern role?
3. Compare Aarav Sharma and Sana Khan for an AI/ML internship.
4. Which candidate has experience with SQL and Data Analysis?
5. Which candidate has experience with LangChain, FAISS, and RAG?

## Future Improvements

- Add cross-encoder-based reranking.
- Improve duplicate chunk removal.
- Implement candidate-level comparison.
- Add advanced retrieval evaluation metrics.
- Integrate SQLAlchemy for persistent application data.
- Improve the Streamlit interface.
- Add support for more document formats.

## Author

**Dheeraj Thapa**

- GitHub: [Dheeraj587](https://github.com/Dheeraj587)

---

*This project demonstrates practical implementation of Advanced RAG concepts, hybrid information retrieval, vector databases, and LLM-powered question answering.*