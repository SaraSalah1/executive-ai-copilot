# UI design implementation

The Streamlit workspace follows the supplied Executive AI Copilot UI/UX concept.

## Main pages

- **Copilot:** product overview, session metrics, task shortcuts, chat composer, conversation history, structured answers, workflow status, and cited excerpts. The conversation can be cleared from this page.
- **Knowledge Base:** PDF upload and indexing controls, available-document list, and a source viewer for retrieved evidence.
- **Agent Workflow:** Research, Analysis, and Review stages, supported-answer and insufficient-evidence states, and expandable evaluation guidance.

The public demo does not ask visitors for an API key. Hosted answer generation reads a project-managed key from Streamlit Secrets; local developers use `.env`. The interface discloses that questions and retrieved passages are sent to Groq.

## Visual tokens

- Deep navy `#101827`
- Primary blue `#2563EB`
- Teal `#0F766E`
- Light background `#F8FAFC`
- Success text `#15803D`
- Warning text `#B45309`
- Inter typography with system sans-serif fallbacks

Dark mode is available from the sidebar. Status always includes a text label as well as color. The agent view reports workflow state, not internal model reasoning.

## Scope notes

The mockup proposes a dual-RAG design and optional persistent chat history. This MVP uses Chroma retrieval and session-only chat history; account sign-in and cross-device persistence are not implemented yet. The public demo is intended for documents users are authorized to use.

