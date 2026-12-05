# Executive AI Copilot

**Created by [Sara Salah](https://github.com/SaraSalah1).**

A responsive Streamlit app for asking questions about approved PDF reports. It retrieves page-aware passages, runs a Research → Analysis → Review workflow with LangGraph, and shows citations so users can inspect the evidence.

## Features

- PDF upload, indexing, retrieval, and source excerpts with page numbers.
- LangGraph Research, Analysis, and Review stages with visible progress.
- Groq answers using the API key entered by the current user.
- Citation review that flags answers when citations cannot be verified.
- Responsive workspace with Overview, AI Copilot, Knowledge Base, Agent Workflow, Evaluation, and Chat History pages.
- Local Chroma index using an offline hashing embedding by default.

## Run it locally

You need Python 3.11 or newer and your own Groq API key. Your key is not included in this repository.

1. Download or clone this repository and open its folder in VS Code.
2. In the VS Code terminal, create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

3. Copy `.env.example` to `.env` and paste your own Groq key after `GROQ_API_KEY=`. Keep `.env` private; Git ignores it. You can instead leave the variable blank and enter your key in the app sidebar.
4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open the local address printed by Streamlit, usually `http://localhost:8501`.
6. Open **Knowledge Base**, upload one or more text-based PDFs, and click **Index / refresh knowledge base**. Then ask a question in **AI Copilot** or **Agent Workflow**.

The provided repository intentionally excludes the PDFs, generated index, and API keys. Each person supplies their own documents and their own API key. No one else’s `.env` or key is needed to run the app.

## VS Code shortcut

The included task `Run Executive AI Copilot demo` starts Streamlit from the VS Code Tasks menu after dependencies are installed.

## Embeddings

The default `hashing` backend works offline and downloads no model. For stronger semantic matching, install `requirements-semantic.txt` and set `EMBEDDING_BACKEND=sentence-transformers` in `.env`; the first run downloads the configured model.

## Deploy

The app is designed for Streamlit Community Cloud. Connect this repository, choose `app.py` as the entry point, and deploy. Do not add your personal Groq key to the host's secrets for a public demo; leave `GROQ_API_KEY` unset so each visitor enters their own key in their session. Uploaded PDFs and indexes are isolated by browser session; Cloud storage and chat history are temporary in this demo.

**Live demo:** [executive-ai-copilot-demo.streamlit.app](https://executive-ai-copilot-demo.streamlit.app/)

## Project scope

This MVP provides document retrieval and evidence-grounded answers for human decision-makers. It does not execute transactions or make decisions. Chat History is currently limited to the active browser session; persistent accounts and cross-device history are not part of this MVP yet.

See [docs/ui-design.md](docs/ui-design.md) for the screen mapping and [docs/evaluation.md](docs/evaluation.md) for evaluation guidance.

