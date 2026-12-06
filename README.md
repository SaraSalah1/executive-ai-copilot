# Executive AI Copilot

**Built by the DEPI student project team ·**

[Open the latest Streamlit version](https://executive-ai-copilot-demo.streamlit.app/) · [View the source code](https://github.com/SaraSalah1/executive-ai-copilot)

Executive AI Copilot helps people explore PDF reports through a familiar chat interface. It retrieves relevant passages, drafts an answer, and shows the source pages so readers can check the evidence.

## About the project

This project was developed collaboratively as a **Digital Egypt Pioneers Initiative (DEPI) student team project**. It demonstrates how a team can combine document processing, retrieval, a multi-agent workflow, and a user-focused web interface in one working application.

The hosted demo is a project showcase. It is not intended to make decisions or replace a human review of the source documents.

## What it does

- Upload PDFs by dragging them into the workspace or selecting multiple files.
- Prepare files for search and review extracted passages with page references.
- Ask questions in English or Arabic and view cited answers beside their supporting passages.
- Run a LangGraph workflow with Research, Analysis, and Review steps.
- Retry citation formatting when the answer needs repair; unverified claims are flagged.
- Use Arabic OCR for pages whose PDF text encoding is damaged. Pages that remain unreadable are skipped instead of shown as corrupted text.
- Keep, pin, rename, and delete chats in the current browser, including date-range cleanup.
- Switch between light and dark themes and use the responsive chat interface on different screen sizes.

## How the agent workflow works

1. **Research** searches the prepared document index and returns relevant passages.
2. **Analysis** drafts an answer from those passages and adds source citations.
3. **Review** checks citations against the retrieved source IDs and marks unsupported or unverified output.

The workflow supports human review. Always open the cited pages when a decision depends on the answer.

## Technology

- Python and Streamlit for the web application
- LangGraph for the Research → Analysis → Review workflow
- Groq for hosted language-model answers
- Chroma for the local vector index
- Tesseract OCR (`ara` and `eng`) for damaged Arabic/English PDF text
- Browser local storage for chat history on the same device and browser

## Run locally in VS Code

### Requirements

- Python 3.11 or newer
- A Groq API key for AI-generated answers
- Tesseract OCR with Arabic language data if you need OCR for damaged Arabic PDF pages

### Setup on Windows

1. Clone or download this repository, then open its folder in VS Code.
2. Open **Terminal → New Terminal** and create a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your own key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` and set `GROQ_API_KEY=your_key_here`. The `.env` file is ignored by Git and must never be committed.

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

5. Open the local URL printed in the terminal, usually `http://localhost:8501`.
6. In **Your documents**, add PDFs and select **Add and prepare**. Then ask a question in the chat.

For macOS or Linux, create and activate the environment with `python3 -m venv .venv` and `source .venv/bin/activate`. Install the Python dependencies with `pip install -r requirements.txt`, copy `.env.example` to `.env`, and run `streamlit run app.py`.

### VS Code task

After installing dependencies and configuring `.env`, use **Terminal → Run Task → Run Executive AI Copilot demo** to start Streamlit.

## Configuration

The default `EMBEDDING_BACKEND=hashing` option works offline and avoids downloading a model. For stronger semantic retrieval, install `requirements-semantic.txt` and set `EMBEDDING_BACKEND=sentence-transformers` in `.env`; the first run downloads the configured model.

Arabic OCR requires Tesseract and the `ara` trained data. Streamlit Community Cloud installs the packages listed in [`packages.txt`](packages.txt). On Windows, install Tesseract with Arabic language data and set `TESSDATA_PREFIX` to its `tessdata` directory if needed.

## Hosted demo and data notes

The [live demo](https://executive-ai-copilot-demo.streamlit.app/) uses a project-managed Groq key configured in Streamlit secrets. Visitors do not need to enter a key; they share the demo's available API quota. Local users configure their own key in `.env`.

Questions and retrieved passages are sent to Groq to generate answers. Uploaded PDFs and their indexes are temporary to the hosted app session. Chat history is stored in browser local storage on that device and browser; it is not synced across accounts or devices. Avoid uploading sensitive documents to the public demo.

## Repository layout

```text
app.py                              Streamlit interface and chat history
src/executive_copilot/documents.py  PDF extraction, OCR, chunking, indexing
src/executive_copilot/graph.py      LangGraph research, analysis, and review
src/executive_copilot/vectorstore.py Chroma setup and embedding backends
.env.example                        Local configuration template
packages.txt                        System packages for hosted OCR
docs/                               Design and evaluation notes
```

## DEPI project team

Created as a collaborative **DEPI student team project**. The repository and public demo are maintained by **Sara Salah**. The project brings together the team's work across product planning, interface design, document retrieval, AI workflow, and deployment.


