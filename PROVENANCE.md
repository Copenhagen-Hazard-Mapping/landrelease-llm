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
