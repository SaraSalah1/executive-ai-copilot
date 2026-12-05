# Executive AI Copilot

**A DEPI project team project, created by [Sara Salah](https://github.com/SaraSalah1).**

**Live demo:** [Executive AI Copilot](https://executive-ai-copilot-demo.streamlit.app/)

A responsive, chat-style workspace for asking questions about PDF reports and checking cited page sources. LangGraph coordinates the research, analysis, and review behind each answer.

## Features

- Drag-and-drop or browse multiple PDFs (including 100+ at once), processed sequentially with progress and page-level sources.
- Evidence-grounded answers coordinated by a LangGraph workflow.
- Groq answers using a deployment-managed key in the hosted demo; local developers configure their own key in `.env`.
- Citation review that flags answers when citations cannot be verified.
- Arabic-aware OCR fallback for PDF pages with damaged text encoding, with right-to-left source excerpts.
- Chat history saved in the current browser, with pinning, custom names, timestamps, per-chat deletion, date-range cleanup, and clear-all controls.
- One focused workspace: manage PDFs, ask questions, and review cited answers without switching pages.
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

3. Copy `.env.example` to `.env` and paste your own Groq key after `GROQ_API_KEY=`. Keep `.env` private; Git ignores it. The app does not ask for an API key in its interface.
   Arabic OCR fallback also needs Tesseract OCR with the Arabic (`ara`) language data installed. Streamlit Community Cloud installs these from `packages.txt`; on Windows, install Tesseract and set `TESSDATA_PREFIX` to its `tessdata` folder. PDFs still use their regular text layer when OCR is unavailable.
4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open the local address printed by Streamlit, usually `http://localhost:8501`.
6. Expand **Your documents**, drag PDFs into the drop area or click **Browse files** to select multiple at once, then choose **Add and prepare**. Batches of 100+ PDFs are processed sequentially with progress; each file may be up to 200 MB. For very large total uploads, smaller batches are more reliable. Ask your question in the same workspace and open the citations under the answer.

The provided repository intentionally excludes the PDFs, generated index, and API keys. Each person supplies their own documents and their own API key. No one else’s `.env` or key is needed to run the app.

## VS Code shortcut

The included task `Run Executive AI Copilot demo` starts Streamlit from the VS Code Tasks menu after dependencies are installed.

## Embeddings

The default `hashing` backend works offline and downloads no model. For stronger semantic matching, install `requirements-semantic.txt` and set `EMBEDDING_BACKEND=sentence-transformers` in `.env`; the first run downloads the configured model.

## Deploy

**Current demo:** [Executive AI Copilot on Streamlit](https://executive-ai-copilot-demo.streamlit.app/). The repository also includes a Dockerfile and Render Blueprint so the app can be hosted on Render as a second option.

To deploy on Render, create a **Blueprint** from this public repository and enter `GROQ_API_KEY` when Render requests the secret. The key belongs in Render's encrypted environment settings only; never commit it to GitHub. Visitors share the hosted service's Groq quota. Questions and retrieved passages are sent to Groq. The included free Render plan can sleep while idle and its local files are temporary, so uploaded PDFs, indexes, and chat data should be treated as ephemeral. Use only non-sensitive documents.

## Project scope

This MVP provides document retrieval and evidence-grounded answers for human decision-makers. It does not execute transactions or make decisions. Chat history is saved in the browser's local storage, so it remains after a reload in that browser. It is not synced across browsers or devices; clearing browser storage removes it. Uploaded PDFs and their indexes remain temporary and are not saved with chat history. Account sign-in and cross-device history are not part of this MVP yet.

See [docs/ui-design.md](docs/ui-design.md) for the screen mapping and [docs/evaluation.md](docs/evaluation.md) for evaluation guidance.

