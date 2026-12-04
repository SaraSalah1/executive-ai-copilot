# UI design implementation

The Streamlit workspace follows the supplied Executive AI Copilot UI/UX concept.

## Screens

- **Overview:** product purpose, user groups, source-document count, and an entry point to ask a question.
- **AI Copilot:** task shortcuts, chat composer, structured answer, workflow status, and cited source excerpts.
- **Knowledge Base:** approved PDF list, upload and indexing controls, and a source viewer for retrieved evidence.
- **Agent Workflow:** Research, Analysis, and Review stages, plus supported-answer and insufficient-evidence states.
- **Evaluation:** agreed quality dimensions, with no unmeasured scores displayed as results.
- **Chat History:** browser-session-only conversation history with a clear action.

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

The mockup proposes a dual-RAG design and optional persistent chat history. The first implementation uses one Chroma collection and session-only chat history; those choices keep the MVP aligned with the Project Plan and avoid retaining questions by default. Public deployment and enterprise access management are outside the current MVP.

