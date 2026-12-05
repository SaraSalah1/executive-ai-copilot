# Project Structure

## Folders

- `src/executive_copilot/` — PDF ingestion, settings, vector store, and LangGraph workflow
- `data/pdfs/` — Local approved PDFs (ignored by Git; create this folder or upload through the app)
- `data/chroma/`, `data/uploads/`, `data/session_chroma/` — Local generated indexes and session uploads (ignored by Git)
- `docs/` — Architecture, evaluation, UI design, and project structure notes
- `.streamlit/` — App theme and Streamlit configuration
- `.vscode/` — VS Code task for running the demo

## Important files

- `app.py` — Streamlit interface and session handling
- `.gitignore` — Files that should not be uploaded to GitHub
- `.env.example` — Blank example settings; never put a real key in this file
- `requirements.txt` — Python dependencies for the default app
- `requirements-semantic.txt` — Optional sentence-transformer dependencies
- `README.md` — Setup, usage, and live demo link
