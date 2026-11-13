# Record extraction

The record extraction turns free-text incident records into structured data coded to the ontology:

- weapon type, activation, target and perpetrator, each as a concept;
- whether legacy ordnance was involved;
- six casualty counts;
- the place named in the text, resolved to a district or a province.

Each value comes with a confidence. A field is left unresolved, with a reason, where the text does not support an
answer.

The model is Gemma 4 26B A4B, run locally with Ollama. No extraction text goes to an external service. The Gate 1
dataset is the Action on Armed Violence (AOAV) explosive-violence records for one country. Each run is evaluated against
AOAV's own coding, translated through a crosswalk where needed. That coding is a reference, not ground truth.

**Terms of the AOAV data.** Attribution: "Source: Action on Armed Violence (AOAV), explosive violence data". AOAV's
terms of use are to be confirmed by CHM. Until they are, the data and the outputs derived from it are for internal use
only. The repository holds no AOAV record and no rule derived from the records: the field mapping, the mine stratum's
rule and the province aliases are in the private rules folder (`PRIVATE_RULES_DIR`). The tests and the docs name AOAV's
field names and three of its category labels, to describe the format the reader expects. The layers handed over to
LandRelease place each record at its town, so their points are town centroids, never incident locations.

This document describes the code as of commit `2d8b97a`. Commands are run from the repository root.

## Contents

- [Ingesting a dataset](#ingesting-a-dataset)
- [Inputs by role](#inputs-by-role)
- [Outputs](#outputs)
- [Scoring](#scoring)
- [The figures](#the-figures)
- [The database](#the-database)
- [The app](#the-app)
- [Reproducibility](#reproducibility)

## Ingesting a dataset

### The settings

Every input is a path in `.env`. The source files stay outside the repository.

| Key | What it names |
|---|---|
| `EXTRACT_CORPUS_FILE` | The corpus: a GeoJSON file of points, one feature per record |
| `EXTRACT_ONTOLOGY_DIR` | The directory of CHM's ontology workbooks |
| `EXTRACT_CONCEPTS_FILE` | The owner's concepts file: the concept lists, by stable ID and expected label |
| `EXTRACT_CROSSWALK_FILE` | The owner's crosswalk: entries, extensions and equivalences beside CHM's sheet |
| `GAZETTEER_ADM1_FILE` | The province boundaries (ADM1) |
| `GAZETTEER_ADM2_FILE` | The district boundaries (ADM2) |
| `GAZETTEER_DISTRICTS_FILE` | The owner's district table: each district's province and aliases |
| `EXTRACT_OUTPUT_DIR` | Where the runs are written. It is refused inside the repository, because the outputs hold quotes from the records. |
| `DEV_DATABASE_URL` | The development database, for `load` only, under the local guard |

The model, its pinned digest prefix, the options, the seeds, the timeouts and the corpus's field names live in
`src/landrelease_llm/extraction/rules/extraction.json`, not in `.env`. So `LLM_MODEL` and `LLM_BASE_URL`, which are
the Ask page's, can never send extraction text anywhere.

### The commands

Run them in this order, or all four at once with `ingest`.

1. **Check the inputs.** Read-only; it calls no model and connects to nothing.

   ```bash
   .venv/bin/python -m landrelease_llm.extraction check
   ```

   It reads:
   - the ontology tree (or the one given with `--ontology-dir`);
   - the concepts file and both crosswalks;
   - when they are set, the gazetteer and the corpus.

   It lists everything that would stop a run. `--compare DIR` compares a second tree with the first by stable ID.

   Exit codes: 0 nothing stops a run; 1 something does, listed at the end; 2 an input could not be read.

2. **Run the extraction.**

   ```bash
   .venv/bin/python -m landrelease_llm.extraction run --code-revision <rev> --all
   ```

   - **Records:** without `--all` it runs the sample (below); with it, every record. One request goes to Ollama on
     loopback per record.
   - **Pilot:** `--pilot PILOT_JSON` keeps the pilot's report in the manifest. The pilot (`pilot`) is an optional
     earlier step that runs its records three times: twice with thinking off and once with it on. These three passes
     are the default, from the rules file (`pilot.passes`); `--passes` runs fewer, for example
     `--passes off-1 off-2`.

   Exit codes: 0 done; 1 refused before any request, every problem listed; 2 an input could not be read; 3 the model
   refused or stopped the run.

3. **Evaluate.** It never calls the model.

   ```bash
   .venv/bin/python -m landrelease_llm.extraction evaluate --code-revision <rev> RUN_DIR
   ```

   It scores a complete run against the reference and writes `metrics.json`, then the figures. Several run
   directories given together are also compared with each other.

   Exit codes: 0 written; 1 a run is not complete, or its workbooks are not the tree in use; 2 an input could not
   be read; 4 `metrics.json` written but the figures not.

   `figures RUN_DIR` draws the figures again; it reads no `.env` key.

4. **Load into the database.**

   ```bash
   .venv/bin/python -m landrelease_llm.extraction load RUN_DIR --current
   ```

   It stores one complete run in schema `extraction` of the development database, in one transaction.
   - `--current` makes the run its source's current run. It applies only to a run of every record.
   - `--replace` replaces a run loaded before.

   Exit codes: 0 loaded; 1 refused, nothing written; 2 an input could not be read, or `DEV_DATABASE_URL` is unset or
   not local; 4 a database error, rolled back.

**All four at once:**

```bash
.venv/bin/python -m landrelease_llm.extraction ingest --code-revision <rev> --all
```

- **How it runs:** `check`, `run`, `evaluate` and `load`, through the same functions as the commands, with
  `--current` for `--all`.
- **On a failure:** it stops at the first failure with that step's exit code, and logs the commands to continue, in
  order.
- **No resume of its own:** continue with those commands.

### How long each takes

Times are given only as measured, each with the hardware it was measured on: AOAV, `<N>` records.

| Command | Time | Hardware |
|---|---|---|
| `run --all` | `<h>` h `<min>` min for `<N>` records, `<s>` s per record (from the manifest's start and end) | MacBook Pro (MacBookPro18,2), Apple M1 Max, 10 cores, 64 GB |
| `evaluate` | not measured | — |
| `check` | not measured | — |
| `load` | not measured | — |

### What each writes

- **`check`** writes nothing.
- **`run`** writes a run directory `<EXTRACT_OUTPUT_DIR>/<run ID>`. The run ID is the start time in UTC and the code
  revision.
  - **Before anything is written,** the model is identified. A digest that does not start with the pinned prefix
    writes nothing.
  - **The files:** `manifest.json` first. Then `replies.jsonl` and `evidence.jsonl`, one line per record as it comes,
    so a stop loses at most the record in progress. At the end, `extraction.csv` and `areas.json`, and the
    manifest's end time and counts.
  - **A failed record:** a reply refused (not JSON, not matching the schema, cut, or carrying thinking text) or timed
    out makes the record `failed`, with its raw reply kept, and the run goes on.
- **`evaluate`** writes into the run directory:
  - `metrics.json`;
  - `figures/` (the PNG files);
  - the owner's review files `review.csv` and `no_match_places.csv`;
  - for a sample run, `disagreements.csv`.
- **`load`** writes rows into `extraction.runs`, `extraction.records` and, with `--current`, `extraction.current`.
  It writes no file.

### How to resume

When Ollama stays unavailable after the client's one retry, the run stops: exit 3, with the record in progress not
written. Continue in this order:

```bash
.venv/bin/python -m landrelease_llm.extraction run --code-revision <rev> --resume RUN_DIR
.venv/bin/python -m landrelease_llm.extraction evaluate --code-revision <rev> RUN_DIR
.venv/bin/python -m landrelease_llm.extraction load RUN_DIR --current
```

- **What `--resume` skips:** the records already in `replies.jsonl`.
- **What it refuses:** a resume unless these equal the manifest's:
  - the code revision;
  - the rules file's SHA-256;
  - the prompt version;
  - the model's digest;
  - every input's SHA-256, each workbook's included.

### Seeing the result

```bash
scripts/run_app.sh
```

Open `http://127.0.0.1:8501` and choose the Extraction page (see [The app](#the-app)).

### What a dataset must have today

**A dataset must have the AOAV corpus's fields today.** The reader takes a GeoJSON file of points whose features
carry:

- **the ID field** `event_id`, unique;
- **the text field** `eventDescription`, the only part of a record the model reads;
- **the reference fields:** `explosiveWeapon1`, `activationMethod`, `unexploded`, `perpetratorGroup`,
  `intendedTarget`, `civiliansKilled`, `civiliansInjured`, `armedKilled`, `armedInjured`, `totalCasualties`, `admin1`,
  `launchMethod` and `suicideAttack`.

The names come from the private rules (`corpus` in `extraction.json`, in `PRIVATE_RULES_DIR`). A missing or repeated ID refuses the whole file before anything runs, and so does an ID that a spreadsheet would read as a formula: one starting with `=`, `+`, `@`, a tab or a carriage return, or with `-` unless the rest is digits. The ID is the first column of `extraction.csv`, which code reads back and so is written unescaped. An ID holding a control character (U+0000 to U+001F, U+007F to U+009F: ESC, BEL, a line break) is refused as well, so it never reaches the terminal through the run's log; the log also writes every record ID with its unprintable characters escaped.

**Another source needs its own reader.** The IKMAA reports are one example. If the reports are scans, they need OCR
first.

## Inputs by role

| Input | Role | Seen by the model |
|---|---|---|
| The corpus | The records: each one's description, its reference fields and its point | **The description only** |
| The ontology tree | The nodes with both IDs: the interim ID the ontology reader makes and CHM's stable ID, joined by name | No |
| The concept lists | Built from the owner's concepts file: each list is a root with every node below it, minus excluded nodes, or explicit nodes | **Yes:** each entry's stable ID, label and short description |
| The crosswalk | CHM's sheet and the owner's file. The owner's file adds entries, fallbacks, **extensions** (extra targets for one of CHM's entries) and **equivalences** (sibling nodes that name the same actor). | No |
| The gazetteer | The province and district boundaries; names matched exactly after a fixed normalisation | No |
| The district table | The owner's: each district's province (authoritative) and its common spellings | No |

**What the model sees:** two messages per record.

- **The fixed part:** the instructions and the concept lists. It is byte-identical for every record of a run, so
  Ollama can reuse its processed prefix.
- **The record's description.**

Nothing else of the record is sent: no reference field and no point. The model is not told AOAV's coding.

**What the model returns:** a JSON object that must match a schema built from the concept lists. Every field holds
a value, the exact words that support it, and the model's own confidence.

**The checks after the reply,** in order for each field:

- **Grounding:** the evidence must occur in the description. Otherwise the value becomes unresolved, reason
  `not_grounded`.
- **The field's own check:**
  - a concept must be in its list;
  - an activation is kept for IED types only (`not_ied`);
  - a count must be among the numbers its evidence gives (`vague` for a vague form);
  - the place goes to the gazetteer.
- **Confidence:** the lower of the model's level and the check's cap.

The event class is derived from weapon type, activation and legacy ordnance, never asked.

**The sample** (a run without `--all`): every record of the mine stratum, and a seeded random stratum of the other
records. The mine stratum is defined by conditions on reference fields, in the private rules (`sample.mine_stratum`). Selecting the strata reads
those fields; nothing of them reaches the model.

## Outputs

A run directory holds:

| File | What it holds |
|---|---|
| `manifest.json` | The run's identity and settings (see [Reproducibility](#reproducibility)), its status, start and end, and counts by status |
| `replies.jsonl` | The model's raw reply per record, with the call's number in the process |
| `evidence.jsonl` | Per record and field: the final value and its reason, the evidence and its offsets, the numbers found, the model's level, the cap and the final confidence; both concept IDs and the label; the place and the event class |
| `extraction.csv` | One row per record (below) |
| `areas.json` | The areas the run resolved to: ID, name and level |
| `metrics.json` | The evaluation (below) |
| `figures/` | The PNG figures |
| `review.csv`, `no_match_places.csv` | The owner's review files: wrong legacy-ordnance and perpetrator answers with their evidence, and place names the gazetteer does not know. For the owner only. |
| `disagreements.csv` | A sample run only: disagreements drawn with a recorded seed, for the owner to mark |

**What every file carries:**

- **The attribution line and every workbook's SHA-256:** as keys in the JSON files, on every line of the JSON-lines
  files, and as the `source` and `ontology_sha256` columns of the CSV.
- **No geometry and no coordinate:** an area is its ID, name and level.

**`extraction.csv`'s columns, in order** (44):

- **Identity:** `event_id`, `run_id`, `status` (`extracted` or `failed`).
- **The four concept fields** (`weapon_type`, `activation`, `target`, `perpetrator`), each three times:
  - the interim ID;
  - `<field>_stable_id`;
  - `<field>_label`.
- **The other values:** `legacy_ordnance` (yes, no, unclear), then the six counts: `civilians_killed`,
  `civilians_injured`, `armed_killed`, `armed_injured`, `killed_total` and `injured_total`.
- **The event class:** `event_class` (`use`, `victim_activated` or empty).
- **The place:** `place_status`, `place_reason`, `area_id`, `area_name`, `area_level` and `province`.
- **Confidence:** a `<field>_confidence` for each of the eleven value fields, the event class and the place.
- **Attribution:** `source` and `ontology_sha256`.

An empty cell is a null. A failed record keeps its row:

- the concepts `unresolved`, `legacy_ordnance` `unclear`, and the counts empty;
- the place unresolved, without a reason.

**`metrics.json`, by key:**

- **The evaluation's identity:**
  - `run_id`, `code_revision` (the evaluation's), `run_code_revision`, `evaluated`, `selection`;
  - `reference`: the AOAV fields used, the crosswalks', the corpus's and every workbook's SHA-256, and the
    equivalence groups;
  - `inputs_differ`: the inputs, the rules file included, that differ from the run's manifest. They are named, never
    refused.
- **`strata`:** per stratum (`all`, `mine` and `other` for a run of every record; `mine` and `random` for a sample;
  `pilot`):
  - `n`;
  - `fields`: per field the counts scored, correct, more general (with its count at the list's root) and wrong;
    accuracy; unresolved and no reference by reason; and accuracy by confidence. For counts also *within 1*, the
    nulls by reference, and the signed differences of the wrong ones. For legacy ordnance also recall and precision
    for `yes`;
  - `chm_entries`: the target and perpetrator scored on CHM's entries alone;
  - the three confusion tables: weapon type, target and perpetrator;
  - `legacy_ordnance_by_weapon_type` and `casualties_by_suicide_attack`;
  - `place`: the levels resolved to, and how many resolved districts hold the record's point.
- **`corpus.reference_consistency`:** AOAV's own province against the province holding its point. This is a property
  of the reference.
- **`replay`, `compared_with`:** see [Reproducibility](#reproducibility).
- **`disagreements`, `owner_files`:** the draw, and the row counts of the review files.

## Scoring

Each record gives one item per field. The reference comes through the merged crosswalk, and each item keeps whether
its entry is CHM's or the owner's.

**Classes, where both the reference and the model answer:**

- **Correct:** at or below one of the reference's targets.
- **More general:** above at least one target and at or below none. An answer at the list's root is counted apart,
  because it says almost nothing.
- **Wrong:** anything else.

Accuracy is correct over scored.

**Outside accuracy:**

- **Unresolved, by reason:** the model's own answer (`model_unresolved`, `model_unclear`, `not_stated`) or a check's
  (`not_grounded`, `not_in_list`, `not_ied`, `vague`, `ambiguous`, `no_match`), and `failed` for a failed record.
- **No reference, by reason:**
  - `compound`: a weapon value naming several weapons;
  - `out_of_scope`: activation where the weapon is not an IED type;
  - `no_reference`: the crosswalk's decision, or a null reference count.

**The other fields:**

- **Counts** are exact or not; within 1 is noted.
- **The totals** are scored against the sum of their two reference counts.
- **The province** is the resolved one (a district's from the owner's table) against AOAV's, crosswalked.

**Extensions and equivalences:**

- **An extension** adds targets to one of CHM's entries. For example, it can let a specific armed force count where
  CHM's sheet names only a generic one.
- **An equivalence group** maps sibling nodes that name the same actor to the group's first node. This applies to
  target and perpetrator, for the reference and the model alike.

**The CHM-only scoring** (`chm_entries`, the "CHM mapping only" rows) scores CHM's entries without either, so their
effect can be seen.

**Recall, not precision, for legacy ordnance.** AOAV's `unexploded` field is seldom set, even for weapon types that
are legacy ordnance by their nature. So a reference `no` is often a gap in the field, not a finding, and precision
would count those gaps against the model. Recall for `yes`, over every reference `yes`, is the figure to report.
Both are in `metrics.json`.

## The figures

`evaluate` writes the figures right after `metrics.json`, and `figures RUN_DIR` writes them again. They are PNG files
at 200 dpi in `RUN_DIR/figures/`. Every footer holds the run ID, the source line and `n`.

| File | Tab on the page | Input | What it shows |
|---|---|---|---|
| `f0_delivered.png` | Delivered | `extraction.csv` | Records by event class, and by the level of the place found in the text |
| `f1_outcomes.png` | Outcomes | `metrics.json` | Correct, more general and wrong per field, the CHM-only rows included |
| `f2_confidence.png` | Confidence | `metrics.json` | Accuracy by the model's own confidence, for six fields; a level with fewer than 10 records is left out |
| `f3_weapon_confusion.png` | Weapon confusion | `metrics.json` | Weapon type: reference against model |
| `f5_killed_suicide.png` | Casualties by suicide attack | `metrics.json` | The model's total killed against the reference's, by AOAV's suicide-attack field |

- **Strata:** for a run of every record the figures are for stratum `all`. For a sample they are drawn once per
  stratum, with the suffix `_<stratum>`.
- **Missing inputs:**
  - Without `metrics.json`, nothing is written and the command exits 1.
  - Without `extraction.csv`, f0 is skipped.
  - An older `metrics.json` skips f5, or f2's sentence on the UXO block.
  - Each skip is logged.
- **Stale files:** a figure of a known name that was not written this time is removed, so `figures/` never mixes two
  evaluations.

## The database

`load` writes schema `extraction`, revision 0006 (applied by the owner to `landrelease_llm_dev`):

| Object | What it holds |
|---|---|
| `extraction.runs` | One row per loaded run: the source key, the attribution line, the code revision, prompt version, model and digest, the selection, start and end, the counts, every input's SHA-256, the whole manifest and the whole `metrics.json` (NULL until evaluated) |
| `extraction.records` | One row per row of `extraction.csv`: the status, the four concepts by stable ID and label, legacy ordnance, the six counts, the event class, the place and the thirteen confidences. Not stored per record: the interim IDs, `source` and `ontology_sha256`. |
| `extraction.current` | Per source key, the run that stands for it |
| `extraction.records_current` | A view: the records of the current runs |

- **Never stored:** a geometry, a coordinate, evidence, a description or an interim ID.
- **Composite keys:** the source key is part of the foreign keys, so a record or a current row cannot name another
  source's run.
- **A current run cannot be deleted.**

**`load` refuses before any write,** listing every problem:

- the run is not complete;
- `extraction.csv` is missing, has other columns, has another row count than the manifest's, repeats an event ID, or
  holds a row of another run;
- `--current` is given on a run that is not of every record;
- the run is already loaded and `--replace` is not given.

The run's row, its records and the current run commit together or not at all. `--replace` keeps `current` pointing
at the run.

**The connection** is `DEV_DATABASE_URL` under the local guard: loopback, port 5433, database `landrelease_llm_dev`
or one whose name ends in `_test`. Anything else exits 2 before connecting.

**Revision 0003's tables are a different thing.** `rag.extraction_run`, `rag.extraction` and `rag.extraction_concept`
are for prose documents:

- one row per text span of a chunk, with its offsets;
- a confidence from 0 to 1;
- concepts in roles, by **interim** ID.

No code writes them today, and schema `extraction` neither reads nor references them. A later prose extraction, for
the IKMAA reports, may use them or merge them with schema `extraction`. It would have to map interim IDs to stable
IDs, and settle whether quotes may be stored.

## The app

```bash
scripts/run_app.sh
```

The script starts the two-page app on `127.0.0.1:8501`: Ask, the default page, and Extraction.

- **It sets two variables:** the code revision from git (with `-dirty` for uncommitted changes), and
  `HF_HUB_OFFLINE`.
- **The key, for Mistral on the Ask page:** start the script through `with_mistral` (`with_mistral scripts/run_app.sh`),
  which passes the key to that command only.

**Ask** answers questions from the retrieved documents. It uses Gemma 4 26B A4B locally by default, and Mistral Large
4 through the API on request. Each model has its own documents: Gemma may be sent public and internal documents,
Mistral public ones only. See the README's [The web interface](../README.md#the-web-interface).

**Extraction** shows the runs in `EXTRACT_OUTPUT_DIR`, from top to bottom:

1. **The introduction:** two paragraphs on what the page shows, the model and the `ingest` command. It is shown in
   every state of the page.
2. **The run choice:** every run and pilot pass with a manifest, newest first. Each is labelled with its path, its
   selection and its status.
3. **The summary:** the run ID, then:
   - model and digest;
   - prompt version and code revision;
   - selection;
   - extracted and failed;
   - start and end.

   A value the manifest lacks is shown as "—".
4. **The database status:** one read-only query. It shows whether the run is loaded and when, and whether it is its
   source's current run. Otherwise it says that the database is not configured, not reachable, or lacks schema
   `extraction`.
5. **The stratum choice,** for a sample run: it changes the figures and the headline table.
6. **The figures,** in five tabs: Delivered, Outcomes, Confidence, Weapon confusion, Casualties by suicide attack.
   - Each is shown at 900 px.
   - Streamlit's fullscreen view shows it filling the screen, with its aspect ratio kept.
   - Without PNG files, the page says to run `figures RUN_DIR`.
7. **The headline table:** one row per field, with the CHM-only rows after target and perpetrator. Its columns:
   - scored, correct, more general (at root) and wrong;
   - accuracy, with four decimals as stored;
   - unresolved by reason, and no reference by reason.
8. **The records:** `extraction.csv`'s rows in the columns `load` stores.
   - **Filters:** event class, weapon type, province and status; an empty filter means all.
   - **Caption:** the number shown, and the source line.
   - **Never shown:** evidence, interim IDs, `source` or `ontology_sha256`.

**An older or partial run** shows what it has and names what it lacks:

- `extraction.csv` with an older column set, in place of the records;
- `metrics.json` from an older evaluate, in place of the table;
- no figures, no metrics, or no `extraction.csv`.

It never shows a traceback.

**The page never runs, resumes, evaluates, loads or ingests.** It never calls a model, and it never writes a file or
a row.

## Reproducibility

**The manifest** records what fixes a run:

- **Identity:** the run ID and the code revision.
- **The model:** name, digest, quantisation, context length and Ollama version.
- **The settings:**
  - the thinking switch;
  - the options (temperature 0, top_k 1, top_p 1, the seed, `num_ctx` and `num_predict`) and `keep_alive`;
  - the prompt version and the reply schema's SHA-256.
- **The inputs:** every input's SHA-256, the rules file's and every workbook's included.
- **The selection** and the source key.
- **The seeds:** options, sample and pilot.

A resume refuses unless these match (see [How to resume](#how-to-resume)). `evaluate` refuses a run whose workbooks
are not the tree in use, so two tree versions are never scored together.

**Replay:** `evaluate` checks every stored reply again, and each must give its stored evidence line exactly. For the
full run, all `<N>` stored replies reproduce their evidence lines exactly. The checks are deterministic.

**Two runs over the same records:** `evaluate` compares runs given together (`compared_with`). It reports the
byte-identical replies, and for the others which reply fields and which final values differ, on how many records.

**The order effect:**

- **The size:** a re-run with the records in another order changed values in up to about 2 % of records per field.
  Confidence levels changed more often.
- **Where it comes from:** since every stored reply replays exactly, the variation is in the model's answers, not in
  the checks.
- **The cause** is likely Ollama's prompt cache, but this is not proven.

So a run is reproducible from its stored replies, and a new run of the same records is close to it but not
identical.
