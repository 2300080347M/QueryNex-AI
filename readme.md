# DataMind AI – RAG-Based Dataset Question Answering System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-00A98F)](https://github.com/facebookresearch/faiss)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-orange)](https://www.sbert.net/)
[![LLM](https://img.shields.io/badge/LLM-Groq%20API-f55036)](https://groq.com/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://datamind-ai-rag-chatbot-kudgngavnetry64bmpnv29.streamlit.app/)

**DataMind AI** is a Retrieval-Augmented Generation (RAG) application that lets users ask natural-language questions about structured datasets. It retrieves relevant records from an uploaded CSV or JSON dataset and uses a Large Language Model (LLM) to produce answers grounded in the retrieved context.

## Live Application

Try the deployed DataMind AI application:

**[Launch DataMind AI – Live Streamlit App](https://datamind-ai-rag-chatbot-kudgngavnetry64bmpnv29.streamlit.app/)**

The application is hosted on Streamlit Community Cloud. Open the link to access the deployed interface. Availability and live LLM functionality may depend on the deployment configuration and the availability of the configured Groq model/API.

The application is designed to avoid unsupported answers. When the available dataset context does not contain sufficient information, it returns:

> I could not find this information in the provided dataset.

---

## Table of Contents

- [Live Application](#live-application)
- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Run the Application](#run-the-application)
- [Using DataMind AI](#using-datamind-ai)
- [Example Questions](#example-questions)
- [Evaluation and Testing](#evaluation-and-testing)
- [Grounding and Limitations](#grounding-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Security Notes](#security-notes)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Overview

Searching a CSV or JSON file manually can become difficult as the dataset grows or contains multiple related records. DataMind AI provides a conversational interface over that information.

Instead of matching only exact keywords, the application uses semantic embeddings to retrieve records that are relevant to the meaning of a user's question. The retrieved records are then supplied to the configured LLM as context for answer generation.

**The system is dataset-grounded, not a general-purpose chatbot.** Its answers should be supported by the currently loaded dataset and its retrieved records.

## Key Features

- **CSV and JSON input:** Load supported structured datasets.
- **Data inspection:** Preview records and inspect dataset information.
- **Preprocessing:** Handle missing values and duplicate records as implemented by the data-processing pipeline.
- **Document preparation:** Convert records into searchable text while retaining source metadata.
- **Semantic embeddings:** Generate text embeddings using Sentence Transformers.
- **Vector search:** Retrieve semantically relevant records with FAISS.
- **LLM integration:** Generate responses through the Groq API.
- **Grounded responses:** Provide retrieved context to the LLM and use a fixed fallback when evidence is insufficient.
- **Source visibility:** Inspect retrieved records and relevance information where available in the interface.
- **Evaluation support:** Run or review dataset question-answering evaluation.
- **Modular codebase:** Keep data loading, embeddings, retrieval, LLM interaction, evaluation, and UI code in separate modules.

> Feature availability and exact page names depend on the implementation in the current repository version.

## How It Works

```mermaid
flowchart TD
    A[Upload CSV or JSON] --> B[Load and validate dataset]
    B --> C[Clean and preprocess records]
    C --> D[Convert records into documents]
    D --> E[Generate embeddings]
    E --> F[Build or load FAISS index]

    G[User question] --> H[Generate question embedding]
    H --> I[Search FAISS index]
    F --> I
    I --> J[Retrieve top-k records]
    J --> K{Sufficient relevant evidence?}
    K -- No --> L[Return fixed fallback response]
    K -- Yes --> M[Send question and retrieved context to Groq LLM]
    M --> N[Generate dataset-grounded answer]
    N --> O[Display answer and supporting sources]
    L --> O
```

### Retrieval-Augmented Generation workflow

1. **Load:** The user supplies a CSV or JSON dataset.
2. **Preprocess:** The application validates and prepares the records.
3. **Prepare documents:** Useful fields from each record are converted into searchable text.
4. **Embed:** Sentence Transformers converts document text into dense numerical vectors.
5. **Index:** FAISS stores the vectors for similarity search.
6. **Retrieve:** The user's question is embedded and compared with indexed documents.
7. **Validate:** The retrieval results are checked against the configured relevance criteria.
8. **Generate:** Relevant context and the question are sent to the configured Groq model.
9. **Respond:** The application displays the answer and available source information, or the required fallback when evidence is insufficient.

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python | Application logic |
| Data processing | Pandas | Load and prepare tabular data |
| Embeddings | Sentence Transformers | Convert text into vectors |
| Embedding model | `all-MiniLM-L6-v2` | Semantic text representations, if configured |
| Vector search | FAISS (`faiss-cpu`) | Similarity search over embeddings |
| LLM provider | Groq API | Hosted model inference |
| User interface | Streamlit | Interactive web application |
| Configuration | `python-dotenv` | Load environment variables |
| Testing | Pytest | Automated tests |

The exact model and configuration used at runtime are determined by the repository settings and environment variables.

## Project Structure

The repository is organized by application responsibility. The following is a high-level guide; consult the current repository tree for the exact filenames.

```text
DataMind-AI-RAG-chatbot/
├── app.py                 # Streamlit application entry point
├── requirements.txt       # Python dependencies
├── .env.example           # Environment-variable template
├── .gitignore
├── pytest.ini
│
├── data/                  # Sample dataset(s)
├── src/                   # RAG and backend components
├── ui/                    # Streamlit interface components
├── tests/                 # Automated tests
├── docs/                  # Project documentation
├── reports/               # Evaluation reports
├── screenshots/           # Application screenshots
├── scripts/               # Utility scripts
└── storage/               # Local index or application storage
```

## Requirements

- Python 3.10 or newer (use the Python version supported by the installed dependencies).
- Git.
- Internet access for installing packages and downloading the embedding model.
- A Groq API key for live LLM responses.
- A supported CSV or JSON dataset.

The embedding model may be downloaded the first time it is loaded. The first startup can therefore take longer than subsequent runs.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/2300080347M/DataMind-AI-RAG-chatbot.git
cd DataMind-AI-RAG-chatbot
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation of FAISS or another package fails, check that your Python version and operating system are supported by the package version specified in `requirements.txt`.

## Configuration

### 1. Create your environment file

Copy `.env.example` to `.env`.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

### 2. Add your Groq API key

Open `.env` and set the variables supported by your repository configuration. For example:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Use a model identifier currently available to your Groq account. Do not assume that a model name in an old tutorial is still available.

If your application reads additional settings (for example, retrieval `TOP_K`, a similarity threshold, or an application mode), retain the variable names and defaults defined in `src/config.py` and `.env.example`. The example above is not a replacement for the repository's actual configuration schema.

Get an API key from the [Groq Console](https://console.groq.com/).

## Run the Application

From the project root, with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal, typically:

```text
http://localhost:8501
```

Open that address in your browser.

To stop the application, press `Ctrl+C` in the terminal.

## Deployment

The project has a hosted Streamlit deployment:

- **Live application:** [https://datamind-ai-rag-chatbot-kudgngavnetry64bmpnv29.streamlit.app/](https://datamind-ai-rag-chatbot-kudgngavnetry64bmpnv29.streamlit.app/)
- **Hosting platform:** [Streamlit Community Cloud](https://streamlit.io/cloud)

To deploy your own copy:

1. Push the project to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Create a new app and connect the GitHub repository.
4. Select the correct branch and set `app.py` as the main file.
5. Add required secrets (such as `GROQ_API_KEY` and the configured model setting) in the app's Streamlit secrets/settings area, using the variable names expected by the project.
6. Deploy the application and check the deployment logs if startup fails.

Never place API keys directly in source code or commit them to GitHub. The hosted application may need to be restarted or redeployed after dependency or configuration changes.

## Using DataMind AI

1. Start the Streamlit application.
2. Open the dataset upload or dataset explorer area.
3. Upload a supported CSV or JSON file, or select the sample dataset if the application provides one.
4. Review the dataset preview and confirm that the records were loaded correctly.
5. Allow the application to prepare documents, generate embeddings, and build or load the vector index.
6. Open the chat interface.
7. Ask a question whose answer is present in the uploaded dataset.
8. Review the answer and the retrieved source records, if displayed.
9. Ask a question that is not covered by the dataset and confirm that the application returns the required fallback response.

When changing datasets, make sure the application rebuilds or selects the matching vector index. Answers and sources must correspond to the currently selected dataset.

## Example Questions

For a college FAQ dataset, questions might include:

- What courses are offered by the college?
- What is the admission process for B.Tech?
- Which documents are required during admission?
- What are the available departments?
- What facilities are available to students?
- How can a student contact the admissions office?

The actual answers depend entirely on the contents of the loaded dataset.

### Out-of-dataset example

Ask a question about information that is not present in the dataset, such as:

> What is the weather on campus today?

If the dataset does not contain that information, the expected response is:

> I could not find this information in the provided dataset.

## Evaluation and Testing

The project includes a testing and evaluation area intended to assess the RAG workflow. Evaluation should cover both answer quality and whether the answer is supported by retrieved records.

Recommended test categories:

| Test category | What to verify |
|---|---|
| Direct factual question | The correct record is retrieved and the answer matches it |
| Paraphrased question | Semantically equivalent wording retrieves useful context |
| Multi-record question | The answer combines records only when the evidence supports it |
| Missing information | The fixed fallback is returned |
| Unrelated question | The chatbot does not answer from general model knowledge |
| Ambiguous question | The system avoids unsupported assumptions |

### Run automated tests

From the project root:

```bash
pytest -q
```

For more detailed output:

```bash
pytest -v
```

Tests that require external services or credentials should be separated from offline unit tests and clearly identified. Use mocked LLM responses for deterministic pipeline tests where appropriate.

**Report actual test results in `reports/` only after running the tests.** Do not describe unexecuted tests as passing.

## Grounding and Limitations

DataMind AI is designed to reduce unsupported answers through retrieval checks, context-restricted prompting, and a predefined fallback response.

However, RAG does not guarantee that every generated answer is correct. Important limitations include:

- Similarity search can retrieve text that is related in wording but not sufficient to answer the question.
- A relevance threshold may need calibration for each dataset and embedding model.
- The LLM may still misinterpret retrieved context.
- Poorly structured, incomplete, or ambiguous datasets can reduce answer quality.
- Very long records may require careful chunking to preserve context.
- API availability, rate limits, and model availability depend on the LLM provider.
- The quality of the result depends on the quality and coverage of the uploaded dataset.

For high-confidence use, inspect the retrieved sources and validate answers against the original records.

## Troubleshooting

### `ModuleNotFoundError`

Activate the virtual environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### Groq authentication error

- Confirm that `.env` exists in the project root.
- Check that the API key is valid.
- Confirm that the application loads the expected environment-variable name.
- Restart Streamlit after changing environment variables.
- Never paste your API key into source code or commit it to GitHub.

### Model not found or unavailable

Check the model identifier configured in `.env` or the project settings against the models currently available in your Groq account.

### Embedding model download or loading error

Check your internet connection, available disk space, installed package versions, and access to the Hugging Face model repository.

### FAISS installation error

Check Python and operating-system compatibility for the `faiss-cpu` version in `requirements.txt`. Recreate the virtual environment if incompatible packages have been installed.

### Port already in use

Run Streamlit on another port:

```bash
streamlit run app.py --server.port 8502
```

## Security Notes

- Keep `.env` out of version control.
- Never commit API keys, passwords, or private credentials.
- Use `.env.example` only for placeholder configuration values.
- Treat uploaded datasets as untrusted input.
- Do not execute code or commands found inside dataset records.
- Avoid uploading confidential or personally identifiable information unless you have authorization and appropriate safeguards.
- Review the data-retention behavior of local storage before using sensitive datasets.

## Future Improvements

Potential enhancements include:

- Support for additional file formats such as PDF and DOCX.
- Multiple embedding model options.
- Multiple LLM providers.
- Improved reranking of retrieved records.
- More robust answer-to-source verification.
- Dataset-level access controls.
- Exportable evaluation reports.
- Advanced retrieval analytics.
- Persistent conversation management.
- Deployment using Docker or a cloud hosting platform.

## Author

**Kandukuri Mahesh**

- GitHub: [2300080347M](https://github.com/2300080347M)
- Project: [DataMind AI – RAG Chatbot](https://github.com/2300080347M/DataMind-AI-RAG-chatbot)

---

If you find an issue or have a suggestion, feel free to open an issue or submit a pull request.

**DataMind AI – Turning structured datasets into conversational knowledge.**
