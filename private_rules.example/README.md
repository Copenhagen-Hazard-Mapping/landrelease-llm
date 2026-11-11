# Private rules: examples

The schema of the eight files the folder named by `PRIVATE_RULES_DIR` holds, outside the repository (M-12, M-13).
Every value here is a placeholder of the right type; a key in angle brackets stands for one entry of its kind.

| File | Read by |
|---|---|
| `extraction.json` | the record extraction, laid over `src/landrelease_llm/extraction/rules/extraction.json`; a key in both is refused |
| `ontology.json` | the ontology import: how each workbook and sheet is read |
| `exceptions.json` | the ontology import: the workbook rows read as the owner corrected them |
| `allowlist.json`, `denylist.json` | the ontology tagging |
| `documents.json` | ingestion, embedding and retrieval: the documents, the tokenizer and the embedding model, each revision a full 40-character commit hash |
| `marker_exceptions.json` | the note markers per document |
| `masking.json` | the name candidates for masking |

The folder is refused inside the repository. `scripts/check_private_rules.py` checks the owner's folder against the
values the tracked files held before they moved out.
