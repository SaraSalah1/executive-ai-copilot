# Evaluation guide

The project plan proposes measuring retrieval relevance, answer correctness, grounded claims, source-reference accuracy, unsupported-question handling, and workflow reliability. Agree on a fixed question set and thresholds with the mentor before reporting results.

## Suggested evaluation set

For each of the six approved PDFs, prepare questions with expected answers and expected source document/page. Include direct questions answered on one page, multi-document questions, similar terminology with different answers, questions whose answer is absent, and questions that ask for an exact figure, date, or source.

## Record for each run

| Measure | What to record |
| --- | --- |
| Retrieval relevance | Whether a retrieved passage contains evidence needed for the question |
| Answer correctness | Whether the answer matches the reference answer |
| Grounding | Whether every factual claim is supported by retrieved text |
| Citation accuracy | Whether each cited document and page supports the associated claim |
| Abstention | Whether the copilot admits when the answer is not in the indexed documents |
| Workflow reliability | Whether ingestion and question answering finish without errors |

Do not claim the proposed 90% target, or any other target, has been reached until the agreed set has been run and results recorded. Keep document versions and retrieval settings fixed when comparing changes.

