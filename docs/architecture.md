# System Architecture

## Overview

The Executive AI Copilot will process company-related documents and use Generative AI, RAG, and Agentic AI to provide grounded answers and support executive workflows.

## High-Level Flow

Documents
→ Document Processing
→ Chunking
→ Embeddings
→ Vector Database
→ Retrieval
→ LLM
→ Agentic Workflow
→ Executive Response

## Main Components

### Document Processing
Processes and prepares PDF documents for the RAG system.

### Embeddings & Retrieval
Converts document chunks into vectors and retrieves relevant information.

### LLM
Uses the retrieved context to generate grounded responses.

### Agentic AI
Allows the system to reason about tasks and use tools when needed.

### Backend
Provides APIs and connects the AI system with the application.

### Frontend
Provides the interface through which executives interact with the Copilot.
