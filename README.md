# landrelease-llm

Retrieval-augmented generation (RAG) for Copenhagen Hazard Mapping (CHM). The pipeline reads mine-action documents
into PostgreSQL as chunks. It finds the chunks for a question with BM25 and dense retrieval, fused by reciprocal rank
fusion (RRF). A chat model then answers from those chunks only, and cites the chunks it uses. Every answer is recorded.
Questions can be English or Arabic.

The repository also extracts structured records from incident texts with a local model; see
[docs/extraction.md](docs/extraction.md). The app has two pages: Ask and Extraction.

This README is for the person who sets up and runs the pipeline.

## Contents

- [Prerequisites](#prerequisites)
- [Install](#install)
- [Configuration](#configuration)
- [Database](#database)
- [Ingesting documents](#ingesting-documents)
- [Retrieval in the terminal](#retrieval-in-the-terminal)
- [Answers in the terminal](#answers-in-the-terminal)
- [Checking the model connection](#checking-the-model-connection)
- [The web interface](#the-web-interface)
- [An external model (optional)](#an-external-model-optional)
- [Recorded answers](#recorded-answers)
- [Evaluation](#evaluation)
- [Record extraction](#record-extraction)
- [Tests](#tests)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Data policy](#data-policy)
- [Personal data](#personal-data)
- [Authors and license](#authors-and-license)

## Prerequisites

- **Python 3.14.** `.python-version` names it. `pyproject.toml` allows Python 3.11 or later, but the tests have run on
  3.14 only.
- **uv**, for the install.
- **Docker**, for the database container. The image is built from `docker/testdb/Dockerfile`: PostgreSQL 18 with
  PostGIS 3.6, pgvector (tested with 0.8.6) and pg_textsearch (tested with 1.4.0).
- **The source documents**, in a directory outside the repository, for example `/path/to/sources`. The repository
  holds no documents. The files are named in `documents.json` in the private rules folder (`PRIVATE_RULES_DIR`).
- **Ollama**, with the pinned model `gemma4-26b:q4km`, digest prefix `001e5dafc3c7`. It serves the Ask page's
  default model and the extraction. The name and prefix are pinned in `src/landrelease_llm/answer/rules/answer.json`.
  The extraction's own copy is in `src/landrelease_llm/extraction/rules/extraction.json`, and a test keeps the two
  equal.
- **No API key.** Every model runs on this machine: the Ask page, `ask --answer` and the extraction use the local
  model. An external API is used only if you configure one yourself; see
  [An external model (optional)](#an-external-model-optional).

## Install

From the repository root:

```bash
uv sync --locked --all-extras
```

This installs the exact versions in `uv.lock` into `.venv`, with every extra:

- `embeddings`: BGE-M3, through sentence-transformers;
- `eval`: retrieval metrics;
- `ui`: Streamlit;
- `dev`: pytest and Ruff.

Check:

```bash
.venv/bin/python --version
```

It prints `Python 3.14.x`.

Commands that load the tokenizer or the embedding model run offline (`HF_HUB_OFFLINE=1`) by default. On a new
machine, the first run of the ingestion and of the embedding step must fetch them once;
[The documents](#3-the-documents) shows how.

## Configuration

Settings come from two places:

- **`.env`** in the repository root. Copy `.env.example` to `.env` and fill it in. `.env` is never committed.
- **The process environment**: your shell, for one command or a session.

| Variable | What it does | Read from |
|---|---|---|
| `TEST_DATABASE_URL` | The test database `landrelease_llm_test`. The tests create it and drop it. | `.env` only |
| `TEST_ADMIN_DATABASE_URL` | The database `landrelease_llm_admin_test`, from which the tests create and drop the test database. | `.env` only |
| `DEV_DATABASE_URL` | The development database `landrelease_llm_dev`. Ingestion, retrieval, grading, evaluation and `ask --answer` use it. | `.env` only |
| `UI_DATABASE_URL` | The web interface's own connection to the development database. | `.env` only |
| `LLM_MODEL` | Only for an external model you configure yourself, and for the smoke test: a dated model ID, such as `mistral-large-4-0`. There is no default. An alias with `latest` is refused. | process environment, else `.env` |
| `LLM_BASE_URL` | Only for an external model you configure yourself, and for the smoke test: the server's URL. There is no default: without it, no request goes to any API. An external entry accepts only the Mistral API; the smoke test also accepts a local server on a loopback address. | process environment, else `.env` |

For these two, a value in the process environment wins over `.env`.

The Ask page's local model is not set in `.env`: it is pinned in `src/landrelease_llm/answer/rules/answer.json`. The
extraction's own keys are in [docs/extraction.md](docs/extraction.md#the-settings).

Every database URL above must name the local container: host `127.0.0.1`, `localhost` or `::1`, and port `5433`. The
database must be `landrelease_llm_dev` or a name that ends in `_test`. Anything else is refused before a connection
is opened.

The URLs carry no password in `.env.example`. Add the local password in your own `.env`:
`postgresql://<db-user>:<password>@127.0.0.1:5433/...`.

`UI_DATABASE_URL` uses the same user and password as `DEV_DATABASE_URL`, as in `.env.example`. A read-only role for
the interface is planned; nothing in the repository creates it yet. The code checks only the host, the port and the
database name, as for every local URL.

### Source data and reports

These keys are in `.env.example` with placeholder paths. They are read from `.env` only. Name your own
directories, all outside the repository:

| Variable | What it names | Used by |
|---|---|---|
| `DOCUMENTS_DIR` | The directory of the source PDFs | ingestion, `find_names`, the ingestion check |
| `MASK_NAMES_FILE` | The reviewed names file, for masking | ingestion, `find_names`, the ingestion check |
| `PROSE_REPORT_DIR` | Where the ingestion writes its hyphenation report. It must lie outside the repository. | ingestion |
| `ONTOLOGY_DIR` | The directory of CHM's ontology workbooks | ontology import |
| `ONTOLOGY_REPORT_DIR` | Where the ontology import writes its report. It must lie outside the repository. | ontology import |
| `EVAL_QUESTIONS_FILE` | The evaluation questions, a JSON-lines file outside the repository | grading |
| `PRIVATE_RULES_DIR` | The private rules: the corpus, the AOAV field mapping, the province aliases and the ontology's reading rules (schema in `private_rules.example/`). A value in the process environment wins. It is refused inside the repository. | ingestion, ontology import, extraction, retrieval, the checks |

### Process environment only

| Variable | What it does |
|---|---|
| `MISTRAL_API_KEY` | The Mistral key, only for an external model you configure yourself. A key in `.env` is refused. |
| `DATABASE_URL` | The production database. A `DATABASE_URL` in `.env` is refused. |
| `LANDRELEASE_CODE_REVISION` | The code revision recorded with each answer. `scripts/run_app.sh` and `scripts/run_ui.sh` set it from git. |
| `HF_HUB_OFFLINE` | `1` unless you set it, so no model is downloaded. See [The documents](#3-the-documents). |

### Keeping the key out of every file

Only needed if you configure the Mistral API ([An external model (optional)](#an-external-model-optional)). On a Mac, store the key once in the macOS Keychain:

```bash
security add-generic-password -a "$USER" -s landrelease-mistral -T "" -w
```

The key is not typed on the command line, because `-w` comes last: `security` asks for it twice. `-T ""` means no
application may read the item without asking you first.

Then add this function to your zsh profile (`~/.zshrc`). It passes the key to one command only. When the Keychain
gives no key, it stops instead of running the command with an empty one:

```zsh
with_mistral() {
  local key
  key="$(security find-generic-password -a "$USER" -s landrelease-mistral -w)" || return 1
  [[ -n $key ]] || { echo "no key from the Keychain"; return 1; }
  MISTRAL_API_KEY="$key" "$@"
}
```

Use it in front of a command:

```bash
with_mistral .venv/bin/python -m landrelease_llm.answer.smoke
```

macOS asks for permission to read the item. The key is set for that command and is gone when it ends. Check that it
did not stay in your shell:

```bash
echo "${MISTRAL_API_KEY:-not set}"
```

It prints `not set`.

## Database

### The local container

One container holds the test databases and the development database. It is built from `docker/testdb/`. It listens on
`127.0.0.1:5433`, and keeps its data in a named volume.

The user and password go in an env file outside the repository, readable by you only, so the password never appears
on a command line (where the shell history and `ps` would keep it). Write it with an editor, as two lines:

```
POSTGRES_USER=<db-user>
POSTGRES_PASSWORD=<local-password>
```

Then `chmod 600 <path-to>/testdb.env`, and build and start the container:

```bash
cd docker/testdb
docker build --platform linux/amd64 -t landrelease-llm-testdb:18-3.6 .
docker run -d --platform linux/amd64 --name landrelease-llm-testdb \
  -p 127.0.0.1:5433:5432 \
  --env-file <path-to>/testdb.env \
  -e POSTGRES_DB=landrelease_llm_admin_test \
  -v landrelease_llm_testdb_data:/var/lib/postgresql \
  landrelease-llm-testdb:18-3.6 postgres -c shared_preload_libraries=pg_textsearch
```

Check:

```bash
docker exec landrelease-llm-testdb pg_isready
```

It prints `accepting connections`.

Create the development database once:

```bash
docker exec landrelease-llm-testdb createdb -U <db-user> landrelease_llm_dev
```

### Migrations

All schema changes are Alembic revisions, 0001 to 0006, in `migrations/versions/`. Alembic keeps its version table in
schema `rag`.

Bring the development database to the newest revision:

```bash
.venv/bin/python -m alembic -x target=dev upgrade head
.venv/bin/python -m alembic -x target=dev current
```

The second command prints `0006 (head)`.

Revision 0006 adds schema `extraction`, the record extraction's runs and records.

Without `-x target=dev`, Alembic connects to the test database (`TEST_DATABASE_URL`), which must exist.

### Backup before every ingestion

Back up the development database before every ingestion. `pg_dump` runs inside the container. The dump file goes
outside the repository:

```bash
docker exec landrelease-llm-testdb pg_dump -U <db-user> -Fc -d landrelease_llm_dev \
  > /path/to/backups/landrelease_llm_dev-<date>.dump
```

Check that the dump is readable:

```bash
docker exec -i landrelease-llm-testdb pg_restore --list \
  < /path/to/backups/landrelease_llm_dev-<date>.dump | grep -c "TABLE DATA"
```

It prints the number of tables with data. The number is not 0.

Never drop `landrelease_llm_dev` for a dump that has not been restored once. Check every new dump right after taking
it, before anything writes to `landrelease_llm_dev` again. Restore it into a throwaway database,
`landrelease_llm_restorecheck`:

```bash
docker exec landrelease-llm-testdb createdb -U <db-user> landrelease_llm_restorecheck
docker exec -i landrelease-llm-testdb pg_restore -U <db-user> --exit-on-error -d landrelease_llm_restorecheck \
  < /path/to/backups/landrelease_llm_dev-<date>.dump
```

Compare it with `landrelease_llm_dev`: the rows of `rag.chunk`, `rag.answer`, `extraction.runs` and
`extraction.records`, the indexes in schema `rag`, and the Alembic revision:

```bash
for db in landrelease_llm_dev landrelease_llm_restorecheck; do
  docker exec landrelease-llm-testdb psql -U <db-user> -d "$db" -At -c "
    SELECT current_database(),
           (SELECT count(*) FROM rag.chunk),
           (SELECT count(*) FROM rag.answer),
           (SELECT count(*) FROM extraction.runs),
           (SELECT count(*) FROM extraction.records),
           (SELECT count(*) FROM pg_indexes WHERE schemaname = 'rag'),
           (SELECT version_num FROM rag.alembic_version)"
done
```

It prints two lines. Apart from the database name, they must be equal. The two `extraction` counts hold from revision
0006. For a dump taken before it, which has no schema `extraction`, leave those two lines out. Then drop the
throwaway database:

```bash
docker exec landrelease-llm-testdb dropdb -U <db-user> landrelease_llm_restorecheck
```

Restore, only with a dump that passed this check: drop the database, create it empty, and restore the dump into it.

```bash
docker exec landrelease-llm-testdb dropdb -U <db-user> --force landrelease_llm_dev
docker exec landrelease-llm-testdb createdb -U <db-user> landrelease_llm_dev
docker exec -i landrelease-llm-testdb pg_restore -U <db-user> --exit-on-error -d landrelease_llm_dev \
  < /path/to/backups/landrelease_llm_dev-<date>.dump
.venv/bin/python -m alembic -x target=dev current
```

The last command prints the revision the dump was taken at.

## Ingesting documents

Run the steps in this order. Every command reads `DEV_DATABASE_URL` from `.env`.

### 1. The ontology

```bash
.venv/bin/python -m landrelease_llm.ontology
.venv/bin/python scripts/check_ontology_import.py
```

- The import reads the workbooks from `ONTOLOGY_DIR` and writes its report to `ONTOLOGY_REPORT_DIR`.
- The terminal shows counts and the report's path.
- The check exits 0 when every label the report lists as not taggable is not taggable in the database.

### 2. The names to mask

The report is masked: listed names become `[PERSON-1]`, `[PERSON-2]` and so on. Masking needs a reviewed names
file. Write the candidates once:

```bash
.venv/bin/python -m landrelease_llm.prose.find_names
```

- It writes candidate names to `MASK_NAMES_FILE`. It refuses if the file exists.
- It prints only the number of candidates and the path.
- Then open the file, remove wrong entries and add missing ones. The format is one line per person, with variants of
  that person separated by ` | `.

### 3. The documents

The rules per document live in `documents.json` in the private rules folder (`PRIVATE_RULES_DIR`); its schema is in
`private_rules.example/`. Each entry names:

- the file in `DOCUMENTS_DIR`, its title and document type;
- its language, country and dates;
- its sensitivity, its source organisation and its terms of use;
- whether it is masked;
- how it is chunked.

The documents today:

| File | Chunking | Masked |
|---|---|---|
| `field_report.pdf` | `report`: chapters, items, governorate sections, minefield entries, notes | yes |
| `IMAS_04.10_Ed.2_Am.13_Terms_Definitions_and_Abbreviations.pdf` | `glossary`: one unit per term, then Annex A and the amendment record | no |
| `IMAS_07.11_Ed.2.pdf` | `numbered`: one unit per numbered clause | no |

The same file holds the token limit per chunk (400), the BGE-M3 tokenizer and the embedding model, each pinned to one
revision.

Ingest:

```bash
.venv/bin/python -m landrelease_llm.prose.ingest
```

Every command runs offline (`HF_HUB_OFFLINE=1`) by default. On a new machine, the first run of the ingestion has
`HF_HUB_OFFLINE=0` in front, so it fetches the tokenizer's pinned revision once into the local Hugging Face cache:

```bash
HF_HUB_OFFLINE=0 .venv/bin/python -m landrelease_llm.prose.ingest
```

For each document it prints one line, of this form:

```
<file>: pages <n>, note markers <n>, hyphen decisions <n>, chunks <n>, tokens max <n>, over 400 tokens <n>, masked occurrences <n>; {...}
```

Check:

- `tokens max` is at most 400, and `over 400 tokens` is 0.
- A second run changes nothing: every line ends with `'documents_inserted': 0, 'documents_updated': 0,
  'chunks_inserted': 0, 'chunks_updated': 0, 'chunks_deleted': 0`.
- Review the hyphenation report in `PROSE_REPORT_DIR`. A word wrongly joined goes into `rules/joined_words.json`.

The ingestion refuses to change or delete a chunk that has grades. It names the document, the chunk and what would
change, and writes nothing.

Then embed the new chunks and tag them:

```bash
.venv/bin/python -m landrelease_llm.prose.embed
.venv/bin/python -m landrelease_llm.prose.tag
```

On a new machine, the first run of the embedding step also has `HF_HUB_OFFLINE=0` in front, so it fetches the
model's pinned revision once:

```bash
HF_HUB_OFFLINE=0 .venv/bin/python -m landrelease_llm.prose.embed
```

- The embedding step's last line names the chunks and the chunks with an embedding. Both numbers must be equal.
- The tagging step shows what changed and the tags per scheme. In its line `taggable labels <n>; chunks <n>, tagged
  <n>; tags without a taggable label <n>`, the last number must be 0.

Check the stored chunks against the source documents:

```bash
.venv/bin/python scripts/check_prose_ingestion.py
```

- It reads every document again and checks that each chunk's offsets recover its stored text. It also checks the
  glossary's terms, the report's entries and sections, the terms of use, and that no listed name is stored.
- It prints counts only and exits 0 when every check passes.

## Retrieval in the terminal

```bash
.venv/bin/python -m landrelease_llm.retrieval.ask "Who is a victim in mine action?" --lang en
```

It prints the method and the number of chunks, then one line per chunk: rank, score, document, heading path, pages and
the first 200 characters.

```
rrf, top 10: 10 chunks
1. <score> | <document> | <heading path> | page <n> | <text>
```

Options:

- `--lang` (required): the question's language code, such as `en` or `ar`. BM25 uses it.
- `--method`: `bm25`, `dense` or `rrf`. The default is `rrf`.
- `--k`: how many chunks to show. The default is 10.
- `--doc-type`: a document-type concept ID, as defined in `src/landrelease_llm/ontology/rules/vocabularies.json`. You
  can give it more than once.

Nothing is stored.

## Answers in the terminal

```bash
.venv/bin/python -m landrelease_llm.retrieval.ask "Who is a victim in mine action?" --lang en --answer \
  --code-revision "$(git rev-parse --short HEAD)"
```

- The answer streams to the terminal.
- Then it prints the retrieval used, the flags, the "not in the sources" state, the token counts and the numbered
  sources with an excerpt.
- Then it prints once: "Answers are generated by an AI model and can be wrong. Check the sources." The line is
  printed only; it is not part of the prompt or of the recorded answer.
- The last line is `recorded as answer <id>`.

The answer is recorded with the code revision, so it can be traced to the code that produced it. The revision comes
from `--code-revision`, else from `LANDRELEASE_CODE_REVISION`. Without either, nothing runs.

`--answer` retrieves exactly as the web interface does, so it refuses the retrieval options:

- `--method` and `--k` are refused with `--answer`.
- `--code-revision` and `--model` are refused without `--answer`.

The command uses `DEV_DATABASE_URL`.

The model is the default entry of `src/landrelease_llm/answer/rules/answer.json`: the local model, checked by its
digest before the question is asked. `LLM_BASE_URL` and `LLM_MODEL` do not choose it. `--model <key>` names another
entry of that file's `models` block; the committed file holds only `gemma-local`. Each entry's own list decides which
documents it is sent, as on the Ask page.

## Checking the model connection

```bash
with_mistral .venv/bin/python -m landrelease_llm.answer.smoke
```

It sends one fixed prompt without any document text and prints what the API returned:

```
model: <model ID>
characters received: <n>
finish reason: stop
tokens: prompt <n>, completion <n>
```

- A value the API did not send shows as `missing`.
- A request the provider refuses prints `failed: mistral: HTTP <status>`, followed by the provider's own message.
- Nothing is recorded, and no database is opened.

It tests `LLM_MODEL` at `LLM_BASE_URL`, an API you configured yourself, not the local model. Both must be set; without
`LLM_BASE_URL` it stops before any request. A local server on a loopback address is accepted too.

To try another model for one command, write it out in full:

```bash
with_mistral env LLM_MODEL=<model ID> .venv/bin/python -m landrelease_llm.answer.smoke
```

## The web interface

The Ask page answers with **Gemma 4 26B A4B (local)**, served by Ollama on this machine. It may be sent public and
internal documents. The committed rules offer no other model; an operator can add an external one
([An external model (optional)](#an-external-model-optional)).

### Starting the app

1. Start Ollama, and check that it serves the pinned model:

   ```bash
   ollama list
   ```

   The list shows `gemma4-26b:q4km`, its ID starting with `001e5dafc3c7`. The model name and this digest prefix are
   pinned in `src/landrelease_llm/answer/rules/answer.json`, under `models`. A model with another digest is refused.

   On macOS, Ollama runs as the Ollama app, possibly without a visible menu-bar icon. Quit it with
   `osascript -e 'quit app "Ollama"'`, and start it with `open -a Ollama`.

2. Start the app:

   ```bash
   scripts/run_app.sh
   ```

   It has two pages, Ask and Extraction. `scripts/run_ui.sh` starts the Ask page alone.

### What the scripts do

Either script:

- sets `LANDRELEASE_CODE_REVISION` from `git rev-parse --short HEAD`, with `-dirty` added when the working tree has
  changes;
- sets `HF_HUB_OFFLINE=1` unless it is set;
- starts Streamlit with `.streamlit/config.toml`.

Streamlit listens on `127.0.0.1:8501` only. Open `http://127.0.0.1:8501`.

### The page

- **The sidebar** holds the model, the question's language and the document types. It lists the documents the
  chosen model may be sent, and names the model, the prompt version and the code revision.
- **The AI notice** stands beneath the subtitle, before the first question and while answers are shown: "Answers are
  generated by an AI model and can be wrong. Check the sources." It is plain text, and it is neither sent to the model
  nor recorded.
- **Switching the model**, when the rules offer more than one, takes effect with the next question. Each answer names
  the model that gave it.
- **Each answer** streams in. Below it come the retrieval used, the flags, the token counts and the numbered sources
  with their text.
- **An Arabic answer** reads right to left.
- **Recording.** Every answer and every failed call is recorded, with its provider, model and the sensitivities it
  was sent.
- **The local model.**
  - The page loads it when it opens, showing "Loading the local model …". It loads it again when the last local
    request is more than 30 minutes old, because Ollama has unloaded it by then.
  - While it loads, the page waits.
  - Its digest is checked on every run.
  - A reply that carries thinking text, or whose prompt filled the context window, is refused and recorded as a
    failed call.

The page does not start without the code revision or `UI_DATABASE_URL`, or with `MISTRAL_API_KEY` in `.env`. Gemma
is refused when Ollama is not reachable, or when the model is missing or has another digest.

## An external model (optional)

The committed rules offer only the local model, and no command sends a document passage to an external API unless
you configure one. That is the default because a document's terms may not allow it: check each document's terms
before you mark it `public` in your `documents.json`. An external model is only ever sent `public` documents.

To add the Mistral API:

1. Add its entry to the `models` block of `src/landrelease_llm/answer/rules/answer.json`:

   ```json
   "mistral-api": {
     "label": "Mistral Large 4 (API)",
     "labelled_model": "mistral-large-4-0",
     "client": "openai_compatible",
     "sensitivity": ["public"]
   }
   ```

   Loading the rules refuses an external entry whose `sensitivity` goes beyond `external_sensitivity` (`public`).

2. Set `LLM_BASE_URL=https://api.mistral.ai/v1` and `LLM_MODEL=mistral-large-4-0` in `.env`.

3. Store the key in the Keychain ([Keeping the key out of every file](#keeping-the-key-out-of-every-file)), check the
   connection ([Checking the model connection](#checking-the-model-connection)), and start what needs it with the key:
   `with_mistral scripts/run_app.sh`, or `with_mistral … ask … --answer --model mistral-api`.

The Ask page then offers both models, Gemma still the default. Mistral is refused without the key, without
`LLM_MODEL`, or when `LLM_BASE_URL` is not the Mistral API; Gemma still answers.

To switch the Mistral model, change `LLM_MODEL` in `.env`, for example to the fallback `mistral-large-2512`, then
stop the script (Ctrl-C) and start it again. The Mistral choice then names that model, for example
"Mistral mistral-large-2512 (API)"; it reads "Mistral Large 4 (API)" only for `mistral-large-4-0`.

An `LLM_MODEL` exported in your shell wins over `.env`, so a change in `.env` has no effect while one is exported.
`echo "${LLM_MODEL:-not set}"` shows it; `unset LLM_MODEL` removes it.

## Recorded answers

Two tables hold every answer:

- **`rag.answer`**, one row per question:
  - the question, its language and the filters;
  - the retrieval parameters;
  - the provider, the model requested and the model returned;
  - the prompt version and the code revision;
  - the answer text, the "not in the sources" state, the citations, the citations outside the set and the flags;
  - the token counts and the latency.
  
  A failed call has no answer text, and its `error_class` names the error.
- **`rag.answer_source`**, one row per source sent:
  - its number `n` and its rank;
  - the chunk, its score, the document title and the heading path;
  - the pages and the sensitivity.

The newest answer with its sources:

```bash
docker exec -it landrelease-llm-testdb psql -U <db-user> -d landrelease_llm_dev -c "
SELECT a.id, a.asked_at, a.model_requested, a.prompt_version, a.not_in_sources, a.flags, a.error_class,
       s.n, s.document_title, s.page_from, s.page_to
FROM rag.answer a LEFT JOIN rag.answer_source s ON s.answer_id = a.id
WHERE a.id = (SELECT max(id) FROM rag.answer)
ORDER BY s.n"
```

It prints one row per source.

## Evaluation

The evaluation questions live in a JSON-lines file outside the repository, named by `EVAL_QUESTIONS_FILE` in `.env`.
Each line holds `question` and `lang`, and optionally `"answer_expected": false`.

Grade the chunks first:

```bash
.venv/bin/python -m landrelease_llm.retrieval.grade --query-set <name> --author <name>
```

- Each question's pool is the union of every method's top 10, shown blind: no method, rank or score.
- Enter a grade of 0, 1 or 2 for each chunk. `s` skips a chunk and `q` quits.
- Each grade is stored at once, so grading resumes where it stopped.

Then evaluate the graded set:

```bash
.venv/bin/python -m landrelease_llm.retrieval.evaluate --query-set <name> --code-revision "$(git rev-parse --short HEAD)"
```

- It runs `bm25`, `dense` and `rrf` on every question and stores one run per method.
- It prints `recall@5`, `recall@10`, `ndcg@10`, `mrr@10` and `unjudged@10` for each method.
- It refuses a set in which a question with an expected answer has no chunk graded relevant.
- `--code-revision` is required, so every run names the commit it measured.

Commit before you run `evaluate`, so that the revision you pass describes the code that ran. The command does not
check this itself. `scripts/run_ui.sh` marks a revision with uncommitted changes as `<sha>-dirty`; `evaluate` takes
the revision as you give it.

## Record extraction

The extraction of structured records from incident texts, with a local model, is documented in
[docs/extraction.md](docs/extraction.md). It covers the commands from `check` to `ingest`, what each writes, the
inputs, the scoring, the figures, the database, the Extraction page of the app and reproducibility.

One complete run can be handed to LandRelease as two point layers, `aoav_mine.geojson` (the points of the
mine-action-relevant incidents at high confidence, one class per point) and `aoav_any.geojson` (every point, as a
control):

```bash
.venv/bin/python -m landrelease_llm.handover aoav RUN_DIR --precision city-centroid --code-revision REV
```

It reads `EXTRACT_CORPUS_FILE`, the class table in `EXPORT_CLASSES_FILE` and writes into `EXPORT_LAYER_DIR`. It refuses
a run that is not complete or a corpus whose SHA-256 is not the one the run recorded. AOAV places every record at a
town centroid, so a point is a town with reported incidents, never an incident location. Each layer's `metadata`
records the run, the corpus hash, the class rules, the counts and the terms of use; AOAV's terms are not settled for
public release, so the layers are for internal use.

## Tests

The tests that need no database:

```bash
.venv/bin/python -m pytest -q -m "not db"
```

It ends with `<n> passed, <m> deselected`.

The full suite needs the local container. The tests marked `db` create `landrelease_llm_test` through
`TEST_ADMIN_DATABASE_URL`, and drop it at the end:

```bash
.venv/bin/python -m pytest -q
```

It ends with `<n> passed`. The tests never touch `landrelease_llm_dev`. They never read the `LLM_MODEL` or
`LLM_BASE_URL` in your `.env`.

Lint and format checks:

```bash
.venv/bin/python -m ruff check --output-format=concise src tests migrations scripts
.venv/bin/python -m ruff format --no-cache --check src tests migrations scripts
```

## Known limitations

The operating assumptions and the known security limitations are in [`SECURITY.md`](SECURITY.md), with how to report a
vulnerability.

- **With the Mistral API configured (not the default): temperature 0 is not fully deterministic.** The same question can give different text on a second run.
  The recorded answer text is the record.
- **`mistral-large-4-0`, if configured, can mix languages in Arabic answers.**
- **The model sees only the retrieved chunks.** It gets the top 10 of the retrieval (`sources_k` in
  `src/landrelease_llm/answer/rules/answer.json`). When the passage that answers the question is not among them, the
  answer is the fixed "not in the sources" sentence, or it covers only part of the question.
- **Answer times.** On the owner's probe of 36 English questions, with public documents
  only and Mistral configured for the comparison, the median time was 4.5 s for Gemma and 1.2 s for Mistral. The two numbers measure different things:
  - **Gemma's** is Ollama's own time for a request that was not streamed, on a MacBook Pro (MacBookPro18,2, Apple M1
    Max, 10 cores, 64 GB).
  - **Mistral's** is the recorded latency of a streamed answer over the API, network included.
- **Gemma may decline in its own words.** A decline worded differently from the fixed sentence is flagged
  `no_citation`, not shown as "not in the sources". On the probe's 8 questions whose sources hold no answer, Gemma
  declined 7, one of them in its own words; Mistral declined all 8.
- **An open question is cut.** Both models stop at 800 completion tokens, and the answer is flagged "cut by the token
  limit".
- **The local model file is 18 GB** (`ollama list`).
- **Gemma's Arabic answers are untested.** The owner's probe used English questions only. Arabic can still be
  chosen with Gemma on the Ask page.

## Troubleshooting

These messages come from the code. `<…>` stands for the value in your setup.

- **`no code revision: pass --code-revision or set LANDRELEASE_CODE_REVISION (scripts/run_ui.sh sets it from git)`**
  Pass `--code-revision`, or start the interface with `scripts/run_app.sh` or `scripts/run_ui.sh`.
- **`MISTRAL_API_KEY is not set in the process environment; export it in your shell`**
  Run the command through `with_mistral`.
- **`<path>/.env holds MISTRAL_API_KEY; remove it — the key is exported in the shell, never in a file`**
  Delete the line from `.env`. Keep the key in the Keychain.
- **`<path>/.env holds DATABASE_URL; remove it — it is set only in the owner's shell`**
  Delete the line from `.env`. Export it only for the production steps.
- **`LLM_BASE_URL is not set in .env or in the process environment; name the server to use — there is no default`**
  Only the smoke test and an external model need it. Set it to the API you configured, or use the local model.
- **`LLM_MODEL is not set in .env or in the process environment; set a dated model ID — there is no default`**
  Add `LLM_MODEL=<model ID>` to `.env`.
- **`LLM_MODEL '<model>' is an alias; set a dated model ID`**
  Use a dated ID such as `mistral-large-4-0`, not `…-latest`.
- **`LLM_BASE_URL '<url>' is an external provider; use https`**
  Use `https://`.
- **`LLM_BASE_URL host '<host>' is not a known provider; the known hosts: …`**
  Use the Mistral URL, or a local server on a loopback address.
- **`<key> is not set in .env; see .env.example`**
  Add the key to `.env`. `<key>` is `DEV_DATABASE_URL`, `UI_DATABASE_URL` or `TEST_DATABASE_URL`.
- **`test URL port '<port>' is not the local test container's port 5433`**, **`test URL host '<host>' is not loopback;
  use localhost, 127.0.0.1 or ::1`**, **`local URL database '<name>' is neither 'landrelease_llm_dev' nor ends in
  '_test'`**
  The URL in `.env` names another server or database. Point it at the local container.
- **`<path>/.env: the value of <key> holds another key, <other>; a line break is missing before it`**
  Add the missing line break in `.env`.
- **`cannot reach the local test container landrelease-llm-testdb on 127.0.0.1:5433 — stop and ask the owner to start
  it`**
  Start the container (`docker start landrelease-llm-testdb`).
- **`--answer retrieves as the interface does; --method and --k do not go with it`**
  Leave out `--method` and `--k`.
- **`--code-revision goes with --answer only`**
  Leave out `--code-revision`, or add `--answer`.
- **`--model goes with --answer only`**
  Leave out `--model`, or add `--answer`.
- **`--model '<key>' is not one of the models in answer/rules/answer.json: [...]`**
  Use one of the keys listed.
- **`<variable> is set in the process environment and could reach another server; unset it`**
  `PGHOST`, `PGHOSTADDR`, `PGSERVICE` or `PGSERVICEFILE` is exported in your shell. libpq would use it instead of
  what the URL leaves out. Unset it for the local commands.
- **`refused, nothing written: <document>: chunk seq <n> has <k> grades; its <fields> would change`** (or `it would
  be deleted`)
  The ingestion would change a graded chunk. Nothing was written. Decide about the grades before ingesting again.
- **`failed: mistral: HTTP <status>`**, followed by `provider's message: …`
  The provider refused the request. Its message says why: for example, a wrong key or an unknown model.
- **`mistral: model '<model>' sent reasoning (a thinking chunk) instead of answer text`**
  The model reasoned instead of answering. The reasoning effort each model is sent is listed in `REASONING_EFFORT` in
  `src/landrelease_llm/answer/llm.py`. A model sent `"none"` must not reason at all. For a model sent a higher
  effort, the reasoning is dropped and only the answer text is kept; this message then means that no answer text
  came. If it ends with `: the token limit was reached during reasoning`, the reasoning used up the completion tokens.
  `REASONING_TOKENS` in the same file gives such a model a reasoning budget on top of the 800 answer tokens.
- **`chunks <id> ('<sensitivity>') may not be sent to this provider; allowed: ['public']`**
  A retrieved chunk is not public. Nothing was sent or recorded.
- **`Gemma 4 26B A4B (local) is not available: ollama: ConnectError`** (or `ollama: no connection within 10 s`)
  Ollama is not running. Start it (`open -a Ollama` on macOS).
- **`Gemma 4 26B A4B (local) is not available: ollama: model 'gemma4-26b:q4km' is not in /api/tags; pull it under
  that name`**
  Ollama holds no model under the pinned name. If `ollama list` shows the ID prefix `001e5dafc3c7` under another
  name, copy it with `ollama cp <that name> gemma4-26b:q4km`. A fresh `ollama pull` may give another digest, which
  the page then refuses (next entry).
- **`Gemma 4 26B A4B (local) is not available: ollama: model 'gemma4-26b:q4km' has digest <digest>, expected
  001e5dafc3c7`**
  The pinned name holds another build. Restore the pinned one. A new model needs a new pin in both rules files; that
  is a decision, not a fix.
- In the interface:
  - **`Not started: …`** means a setting is missing. The rest of the message is one of the messages above.
  - **`The database could not be read: <error class>`** means the interface could not reach `UI_DATABASE_URL`.

## Repository layout

```
pyproject.toml        packaging (uv); uv.lock pins versions, .python-version the interpreter
alembic.ini           Alembic configuration (no database URL in it)
.env.example          the keys of .env, without passwords or keys
.streamlit/config.toml  the interface's Streamlit settings: 127.0.0.1, headless, no usage statistics
migrations/           Alembic environment and revisions 0001-0006
src/landrelease_llm/
  database.py         connection URLs from .env and the guards in front of every local connection
  ontology/           the ontology import; rules/ holds the reading rules
  prose/              reading, chunking, masking, storing, embedding, tagging
  private_rules.py    the private rules folder (PRIVATE_RULES_DIR), outside the repository
  retrieval/          search, fusion, ask, grading, evaluation; rules/retrieval.json
  answer/             prompt, chat models (the local model through Ollama; an OpenAI-compatible client), the model choice, recording,
                      smoke test, terminal answers; rules/answer.json
  extraction/         the record extraction: check, run, evaluate, figures, load, ingest; rules/extraction.json
  handover/           the AOAV point layers for LandRelease, written as GeoJSON files
  ui/app.py           the Ask page (Streamlit)
  ui/entry.py         the two-page app: Ask and Extraction
  ui/extraction_page.py  the Extraction page
  ui/extraction_view.py  what the Extraction page shows, as pure functions
scripts/
  run_app.sh          starts the two-page app
  run_ui.sh           starts the Ask page alone
  check_*.py          read-only checks after an import or ingestion
private_rules.example/  the schema of the private rules files, placeholders only
tests/                pytest; tests marked `db` need the local container
docs/extraction.md    the record extraction
docker/testdb/        Docker image for the local test container
  Dockerfile          PostGIS 18-3.6 + pgvector + pg_textsearch
  initdb/             scripts run once on an empty data volume
db/
  rag_schema.sql      schemas `rag` and `ontology`; the baseline of revision 0001
  migrations/         002_multilingual.sql, the source of revision 0002
  smoke_test.sql      run by the test suite against the local test database
```

## Data policy

This repository contains code and configuration only. Documents, CHM's ontology workbooks and vocabularies,
database dumps, credentials and model weights are never committed (see `.gitignore`). The repository's own
vocabulary definitions (`src/landrelease_llm/ontology/rules/vocabularies.json`) are part of the code. Import scripts
read source data from paths outside the repository.

Keep internal data outside the repository, in a folder next to it, for example `../private_data/`: the documents, the
workbooks, the private rules folder, the names file, the question set and every output. The code refuses the
private rules folder, the names file, the outputs, the reports and the question set inside the repository.

- The committed rules (`rules/answer.json`) offer only Gemma, the local model, with public and internal documents.
  No command reaches an external API unless the operator adds an external entry and sets `LLM_BASE_URL`; such an
  entry may be sent public documents only. Only chunks with sensitivity `public` can go to an external provider. The
  code enforces this:
  - `model_choices` (`src/landrelease_llm/answer/models.py`) refuses, when the rules are loaded, an external model
    whose list goes beyond `external_sensitivity`;
  - `prepare_with` (`src/landrelease_llm/answer/answer.py`) restricts the Ask page's retrieval to the chosen model's
    list;
  - `sendable_sensitivity` (same file) is the allowlist by provider: public only for an external provider and for a
    loopback server named only by its address;
  - `check_sendable` (same file) refuses any other chunk before anything is sent, and for an external provider any
    chunk outside `external_sensitivity`.
- The extraction sends nothing to an external service: its client refuses a base URL that is not loopback. Its
  outputs hold quotes from the records, so they stay outside the repository; `EXTRACT_OUTPUT_DIR` is refused inside
  it.
- The names file for `[PERSON-n]` (`MASK_NAMES_FILE`) stays outside the repository.
- Question and evaluation files (`EVAL_QUESTIONS_FILE`) stay outside the repository.

## Personal data

The documents and the incident corpus you load can contain personal data, for example the names of people in
incident reports. This section describes what the code does with that data.

**Where it is processed.** Everything stays on your machine: the database in the local container, the extraction
outputs and the local model, served by Ollama on loopback. The committed rules use no external API. If you add an
external model ([An external model (optional)](#an-external-model-optional)), only documents marked `public` can be
sent to it: their passages, together with the question as typed. Record extraction never uses an external API; its
client refuses a base URL that is not loopback.

**What masking covers.** Masking is applied when a document is ingested, and only to documents whose rule in
`documents.json` says they are masked. It replaces the names listed in the names file (`MASK_NAMES_FILE`) with
`[PERSON-1]`, `[PERSON-2]` and so on: as whole words, spelled exactly as listed, upper and lower case included. The
replacement is made in the stored chunk text, its context and its heading path, so the embeddings, the retrieved
sources and the prompts carry the tokens, not the names. The name pattern (`candidate_patterns` in the private
`masking.json`) masks nothing itself: `find_names` uses it once, on the document named there, to write candidate
names into the names file for you to review. Masking can miss names:

- a name that is not in the names file, or that is spelled, inflected or capitalised otherwise;
- names in documents not marked as masked, and in the titles and other entries of `documents.json`;
- the incident corpus and everything derived from it: record extraction masks nothing;
- names typed into a question.

**What is stored, and where.** How long the data is kept, and deleting it, is up to you; the tool deletes nothing by
itself. These places can hold personal data.

In the database (`DEV_DATABASE_URL`, `UI_DATABASE_URL`):

- `rag.document`: each document's title, file name, source organisation and terms;
- `rag.chunk`: the document text, masked where the document's rule says so; `rag.chunk_embedding`: the vectors
  computed from it;
- `rag.answer`: every question asked on the Ask page or with `ask --answer`, as typed, and the answer text;
  `rag.answer_source`: for each source sent, its document title and heading path. Deleting a document does not delete
  the answers that cited it;
- `rag.eval_query`: the evaluation questions, and the name given to `grade --author`;
- `extraction.runs` and `extraction.records`: each loaded extraction run, and per record its ID in the corpus, the
  extracted fields, the counts and the area found. They hold no description text.

The database dumps from [Backup before every ingestion](#backup-before-every-ingestion) hold all of these tables.

In files, all outside the repository:

- `MASK_NAMES_FILE`: the names themselves;
- `EXTRACT_OUTPUT_DIR`: one directory per run. `replies.jsonl`, `evidence.jsonl`, `review.csv`, `no_match_places.csv`
  and `disagreements.csv` quote the records' text; `extraction.csv` holds the extracted fields per record ID;
- `PROSE_REPORT_DIR`: the hyphen report, with words from the documents as split at line ends, not masked;
- your own inputs: the documents in `DOCUMENTS_DIR`, the corpus in `EXTRACT_CORPUS_FILE`, the questions in
  `EVAL_QUESTIONS_FILE` and the private rules in `PRIVATE_RULES_DIR`.

The handover layers in `EXPORT_LAYER_DIR` hold town points with incident counts and dates: no record text and no
record ID. The Ask page keeps a session's questions and answers in memory, besides recording them. `ask` and
`ask --answer` print to the terminal, and no command writes a log file. Ollama is a separate program; what it keeps
depends on its own configuration.

## Authors and license

Created by **Copenhagen Hazard Mapping** and **GeoLambda GmbH**.

Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH.

Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

To cite this software, see [`CITATION.cff`](CITATION.cff).
