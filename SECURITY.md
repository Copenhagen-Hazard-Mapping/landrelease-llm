# Security

## Reporting a vulnerability

Report a suspected vulnerability privately, through GitHub's private vulnerability reporting: on the
repository page, open the **Security** tab and choose **Report a vulnerability**. Please do not open a
public issue, pull request or discussion for it.

## Operating assumptions

landrelease-llm runs on the operator's own machine, against the operator's own documents and a local database. The
repository ships no documents: you ingest documents of your own, described in your own private rules folder
(`PRIVATE_RULES_DIR`). It is meant to be run only under these assumptions:

- **Trusted documents only.** Ingest only documents whose content you trust. Source text reaches the model as part of
  the prompt and can steer its answers (see the known limitations).
- **The interface binds to loopback, with the Host allow-list set.** `.streamlit/config.toml` sets
  `server.address` to `127.0.0.1` and `server.allowedHosts` to the loopback names, against DNS rebinding. Streamlit
  reads that file from the working directory only, so start the interface with `scripts/run_ui.sh` or
  `scripts/run_app.sh`, which start it from the repository root. Both entry files refuse to serve the app unless
  Streamlit's effective options (config file, environment variables and command-line flags) bind to loopback, allow
  loopback hosts only, keep CORS and XSRF protection on, and keep the agent API off.
- **Remote access only through an SSH tunnel** to that loopback port. Never publish the port.
- **No login.** Anyone who can reach the port can use the interface, its documents and its model choices.
- **The local model only, by default.** The committed rules (`answer/rules/answer.json`) offer only the local model,
  and no command sends a document passage to an external API: the Ask page and `ask --answer` use the rules' entries,
  and without `LLM_BASE_URL` no API request is made. An operator who adds an external entry and sets `LLM_BASE_URL`
  opts in; such an entry may be sent `public` documents only.
- **The sensitivity of each document is the operator's call.** A document's `sensitivity` in `documents.json` decides
  which model may receive it: the local model may receive public and internal documents, an external model public
  ones only. Mark a document `public` only if its terms allow sending it to an external API. The code enforces the
  allowlists; it cannot tell whether a label is right.
- **Local services only, unless the operator configures an external API.** The database URLs read from `.env` are
  refused unless they point to loopback; Alembic's `-x target=production` reads `DATABASE_URL` from the operator's
  own shell only. The local model must be served on loopback. The local clients ignore proxy variables; the
  OpenAI-compatible client honours them, since it carries public text only.
- **Personal data is the operator's to manage.** The documents and the incident corpus can contain personal data.
  What masking covers, where the tool stores such data and what to delete are listed under
  [Personal data](README.md#personal-data) in the README.
- **Private material stays outside the repository.** The private rules folder, the names file for masking
  (`MASK_NAMES_FILE`), the extraction outputs, the handover layers, the ingestion and ontology reports and the
  evaluation questions are refused inside the repository. Keep them, with your documents, in a folder next to the
  repository, for example `../private_data/`.

## Known limitations

- **One database user.** The documented setup uses one database user for the interface, ingestion and migrations,
  and is meant for local use only. No read-only role for the interface exists yet.
- **Source text is not yet delimited in the prompt.** A document's text is not marked as data, so text written as an
  instruction can steer an answer. Answers are shown as escaped plain text with line breaks kept, never as Markdown,
  so an answer cannot load an image or show a link.
- **No authentication in the interface.** See the operating assumptions.
- **The start guard runs after the port is bound.** The entry files check Streamlit's options when a session starts,
  after Streamlit has bound its port. A wrong setting stops the page from serving the app, but it does not stop
  Streamlit from listening. The loopback binding itself comes from `.streamlit/config.toml` and the start scripts.
- **Input size caps are not a parser defence.** PDF, XLSX, JSON, JSONL and GeoJSON inputs are refused above fixed,
  generous size caps, and an XLSX file's declared uncompressed size is checked before it is opened. The caps stop a
  file that would exhaust memory; they are not a defence against a file crafted to attack a parser (pdfplumber,
  openpyxl). Read only files from sources you trust.

This file covers local use.
