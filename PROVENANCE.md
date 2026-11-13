# Provenance of the code in this repository

This repository records where its code and its ideas come from. The distinction matters for
licensing and for review.

## Clean room

Nothing from `github.com/nec-research` is consulted, downloaded or reproduced. Papers may be
read and cited as a source of ideas; prompts, schemas and code are written independently.

## Ideas taken from papers

Every idea taken from a paper is recorded here: the paper, the idea, and where it is used.

### Reciprocal rank fusion

- **Paper:** Cormack, Clarke and Büttcher (2009), "Reciprocal rank fusion outperforms Condorcet and
  individual rank learning methods", SIGIR 2009.
- **Idea:** fuse ranked lists by scoring each item with the sum of 1 / (k + rank) over the lists it appears
  in, with k = 60.
- **Where used:** `src/landrelease_llm/retrieval/fusion.py`, fusing BM25 and dense search; k and the depths
  are in `src/landrelease_llm/retrieval/rules/retrieval.json`. Written independently from the paper's
  formula.

### Read, no idea used

- **arXiv:2509.15098** (TextMineX): read as background; no idea from it is used in this repository, and nothing from
  its code (see the clean room above).

## Rules taken from the owner's review of the source documents

Some rules files hold decisions the owner made by reading the source documents. Each is recorded here: the file, what
it decides, and the source.

### Words joined without a hyphen

- **File:** `src/landrelease_llm/prose/rules/joined_words.json`.
- **Decides:** a word split by a line-end hyphen that is joined without the hyphen, ahead of the reader's rule
  (keep the hyphen unless the joined word occurs elsewhere in the document).
- **Source:** the owner's review of the three prose documents, 2026-10-06: `underwriting` (IMAS 04.10).

### Note-marker exceptions

- **File:** `marker_exceptions.json` in the private rules folder (`PRIVATE_RULES_DIR`; moved out of the repository in
  Phase 6b, M-12).
- **Decides:** note markers the reader's rule cannot find, matched by a short text around the place, never by position.
- **Source:** the owner's review of the report (under its publisher's copyright), 2026-10-06: notes 8 and 77, each checked against the
  note's text.

### Reviewed glossary headwords

- **File:** `src/landrelease_llm/prose/rules/reviewed_headwords.json` — a fingerprint only: the count, the SHA-256 of
  the list (one headword per line) and one SHA-256 per headword; no glossary text.
- **Decides:** what VP.5 of `scripts/check_prose_ingestion.py` compares the stored IMAS 04.10 headwords with.
- **Source:** the owner's review of the 359 headwords against the PDF, 2026-10-06, corrected for G1 (`Foreword` is front
  matter) and G2 (`victim`, `victim assistance`); fingerprint written 2026-10-07.

### Reviewed section headings of the report

- **File:** `src/landrelease_llm/prose/rules/reviewed_sections.json` — a fingerprint only: the count, the SHA-256 of
  the list (one heading per line) and one SHA-256 per heading, each normalised (apostrophes, whitespace, note markers);
  no report text.
- **Decides:** what VP.5c of `scripts/check_prose_ingestion.py` compares the stored section headings of the report with, and
  where VP.5b's chapter boundaries lie.
- **Source:** the owner's list of the report's ten section headings and the five items of section 10, reviewed against
  the PDF, 2026-10-07; fingerprint written 2026-10-07.

## Licences of dependencies added for the answer interface

Each read from the installed package's metadata; added in the Gate 1 phase that built the answer interface
(2026-10-08).

| package | version locked | licence | used for |
|---|---|---|---|
| `httpx` | 0.28.1 | BSD-3-Clause (`License`) | the chat-model client for both providers: Mistral in `src/landrelease_llm/answer/llm.py`, Ollama in `src/landrelease_llm/answer/ollama.py` and `src/landrelease_llm/extraction/client.py`; a direct dependency since 2026-10-08, transitive before |
| `streamlit` | 1.65.0 | Apache-2.0 (`License-Expression`) | the interface, optional extra `ui` |

`mistralai` (Apache-2.0) was removed on 2026-10-08, unused.

## Data the code was built and evaluated on

### AOAV explosive-violence records

- **Attribution:** "Source: Action on Armed Violence (AOAV), explosive violence data".
- **Terms:** AOAV's terms of use are to be confirmed by CHM. Until they are, the data and the outputs derived from it
  are for internal use only. The repository holds no AOAV record and no rule derived from the records: the field
  mapping, the mine stratum's rule and the province aliases are in the private rules folder (`PRIVATE_RULES_DIR`).
  The tests and the docs name AOAV's field names and three of its category labels, to describe the format the reader
  expects.
- **Used for:** the record extraction ([`docs/extraction.md`](docs/extraction.md)) and the layers handed over to
  LandRelease, whose points are town centroids, never incident locations.

## Third-party documents

- This repository ships no third-party documents. Each operator ingests documents of their own and records each
  document's terms of use (`data_terms`), with its sensitivity, in their own private documents list (`documents.json`
  in the private rules folder; its schema is in `private_rules.example/`).
- The committed configuration offers only the local model, so no document passage goes to an external API (owner,
  2026-11-13). An operator who adds an external model may send it only documents marked `public`; mark a document
  `public` only if its terms allow that (see the README's data policy).

### Headings and terms from the owner's documents in the tests

The tests of the reader, the chunker, the stores and the tagging use short strings from one of the owner's documents,
as the structure the code must recognise:

- **Glossary headwords**, multi-word terms of IMAS 04.10, Glossary of mine action terms, definitions and
  abbreviations (Edition 2, Amendment 13). Source: the International Mine Action Standards.

The report's section headings, which these tests used before, are replaced with invented headings of the same shape
(numbered, capitals), and so is its title (2026-11-13). Place names in the test text are invented too. The two
fingerprint files above hold hashes only, no text.
