# UI design implementation

The app uses one conversation-first workspace inspired by familiar AI chat products. Its sidebar holds the app identity, New chat, and recent conversations. The main area has a visible theme switch and document manager, then stays focused on conversation; each answer keeps citations close at hand.

- A wide dashed drop zone in **Your documents** supports drag-and-drop and multi-select PDF uploads, including 100+ files per selection. Files are parsed sequentially and embedded in bounded batches, with progress and a list of any files that need attention.
- Recent chats can be selected or deleted during the active app session.
- Answers show source file names, page numbers, and supporting excerpts.
- A short privacy note explains that questions and relevant passages are processed by the configured AI service.
- LangGraph stages and evaluation controls remain implementation details rather than primary user interface.

The public demo does not ask visitors for an API key. Hosted answer generation reads a project-managed key from Streamlit Secrets; local developers use `.env`.

## Visual tokens

- Deep navy `#101827`
- Primary blue `#2563EB`
- Teal `#0F766E`
- Light background `#F8FAFC`
- Inter typography with system sans-serif fallbacks

Dark mode is available in the main header and uses a consistent navy background, raised slate surfaces, cool-gray text, and blue accents. Light mode uses a soft gray canvas, white surfaces, deep slate text, and blue accents. Status labels use both text and color.

## Scope notes

This MVP uses Chroma retrieval and in-session chat history. Conversations and uploaded documents do not persist across reloads or devices, and account sign-in is not implemented. The public demo is intended for documents users are authorized to use.

