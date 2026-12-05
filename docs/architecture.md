# System Architecture

## Current MVP

The app is a single Streamlit application. It reads approved PDFs, retrieves relevant passages, and uses a LangGraph workflow to draft and review a cited answer.

## Question flow

`PDF upload → page-aware extraction → text chunks → Chroma retrieval → Research Agent → Analysis Agent (Groq) → Review Agent → answer with source pages`

### Documents and retrieval

- `pypdf` extracts text and page numbers.
- `RecursiveCharacterTextSplitter` creates overlapping chunks.
- Scikit-learn hashing embeddings work offline by default; sentence-transformers are optional.
- Chroma stores an index isolated to the browser session. Local PDFs under `data/pdfs/` act as the shared, approved base set; uploaded PDFs are stored separately for each session.

### LangGraph agents

- **Research** retrieves passages above the relevance threshold.
- **Analysis** asks Groq to answer from those passages only. Each user supplies a key through the masked sidebar field; local runs can prefill it from the ignored `.env`.
- **Review** checks that the answer cites retrieved passage IDs and removes unsupported citations.

The graph reports stage status and source evidence. It does not expose hidden model reasoning or perform external actions.

## Data and deployment limits

Chat history is held in Streamlit session state and does not sync across devices. Uploaded PDFs and indexes are temporary on Streamlit Community Cloud. Persistent accounts and cross-device history are not implemented in this MVP.
