# Docuflow Agent

Docuflow Agent answers questions about requirement documents and shows which
document passages support each answer. It is a small Python project intended for
developers who want to try a local document-analysis workflow or adapt it to their
own specifications.

The bundled example is a commercial property insurance configuration document.
The search index, offline answer path, command-line tool, and local MCP server all
work without an account or API key. OpenAI and Anthropic are optional integrations.

## What it does

- Reads `.txt` and `.md` files from a document folder.
- Splits documents into overlapping passages and records document, section, and
  chunk identifiers.
- Searches those passages using local TF-IDF by default, or OpenAI dense
  embeddings when configured.
- Produces a short evidence-based offline answer or asks a hosted model to reason
  over the retrieved passages.
- Checks response structure and citations, retries weak results, and marks
  unsupported questions for human review.
- Exposes the same local document collection through a command-line interface and
  two no-sign-in MCP tools.

Docuflow is a reference implementation, not an insurance underwriting system.
Its answers are limited to the indexed documents and are not a substitute for
underwriter, legal, or compliance review.

## Requirements

- Python 3.10 or newer
- Git (optional, for contributing)
- An OpenAI or Anthropic API key only if you want hosted reasoning; an OpenAI key
  is also needed for OpenAI embeddings

## Install

From the project directory, create an isolated environment and install the pinned
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the environment already exists, activate it and install dependencies with
`python -m pip install -r requirements.txt`.

## Ask a question

The default document folder is `sample_docs/`:

```bash
python -m src.cli "What is the standard building limit?"
```

The command prints one JSON object. A typical answer starts like this:

```json
{
  "answer": "Answer: The standard building limit is $5,000,000 per location. [policy_config_spec::chunk-0003]",
  "citations": ["policy_config_spec::chunk-0003"],
  "needs_human_review": false,
  "retry_count": 0
}
```

Trace events and the measured retrieval score are included in the actual output;
timings and scores depend on the machine, documents, and query.

To use another folder of requirement documents:

```bash
python -m src.cli "Which fields must a submission include?" --docs ./my_requirements
```

The directory may contain nested `.txt` and `.md` files. Other extensions are
ignored. A document's filename (without its extension) is its `doc_id`.

## How a question is handled

```text
 .txt / .md files
        |
        v
 parse sections -> overlapping chunks -> local TF-IDF index
                                      \-> optional OpenAI dense vectors
        |
 question -> retrieve passages -> reason over evidence -> validate citations
                                      |                         |
                          offline sentence selection     retry or review
                          OpenAI / Anthropic (optional)          |
                                                     concise JSON result
```

The workflow is implemented in LangGraph. Its state carries the original and
refined queries, retrieved chunks, tool results, draft, citations, confidence,
review status, retry count, and trace log. Guardrails reject citations that do not
belong to the retrieved chunks. When an answer is weak or unsupported, retries
raise `top_k`, expand the search terms, and add evidence-finding instructions.
Once the retry limit is reached, the result is marked for human review.

### Retrieval and embeddings

Retrieval always has a local TF-IDF index available. It needs no model download,
network connection, or API key. The selected similarity score is returned with
each passage; it is a ranking score, not a calibrated probability.

Set `DOCUFLOW_EMBEDDING_PROVIDER` to choose the embedding path:

| Value | Behavior |
| --- | --- |
| `auto` (default) | Use OpenAI dense embeddings when `OPENAI_API_KEY` is set; otherwise use TF-IDF. |
| `openai` | Try OpenAI embeddings, then fall back to TF-IDF if no key or the API is unavailable. |
| `tfidf` | Use only the local index. |

OpenAI embeddings use `text-embedding-3-small` by default. Change the model with
`DOCUFLOW_EMBEDDING_MODEL`. Embeddings are requested during ingestion and for
each search query; they are not persisted between runs. This path sends document
passages and questions to the configured OpenAI API. Use `tfidf` when documents
must remain local.

### Offline answers and hosted models

Without a reasoning key, Docuflow selects the most relevant complete sentences
from retrieved passages, puts them into a concise answer, and appends the source
chunk ID to each sentence. If there is no relevant evidence, it says so and
requests review rather than inventing a rule.

For hosted reasoning, copy `.env.example` to `.env` and set one provider key:

```dotenv
OPENAI_API_KEY=your-key
# or
ANTHROPIC_API_KEY=your-key
```

Do not commit `.env`; it is excluded by `.gitignore`. If both keys are present,
OpenAI is selected. Model names can be changed with `OPENAI_MODEL` and
`ANTHROPIC_MODEL`. The OpenAI or Anthropic API receives the question and retrieved
evidence. The model may use `lookup_requirement_rule` and
`validate_json_output` during its bounded tool-call loop.

### Human review

When run in a terminal, the CLI prompts for review if the workflow escalates:

```bash
python -m src.cli "What is the weather on Mars?" --interactive-review
```

At the prompt:

- Type `approve` to accept the draft.
- Enter replacement text to record a correction.
- Press Enter to leave the result pending review.

In an interactive terminal, review prompts are enabled by default. Use `--auto`
to guarantee that the command never waits for input:

```bash
python -m src.cli "What is the weather on Mars?" --auto
```

Automated tests and non-interactive terminals do not prompt. The graph uses an
in-memory LangGraph checkpointer to pause and resume the current run. Review state
is not saved across separate CLI processes.

## Use the local MCP server in VS Code

This project includes `.vscode/mcp.json`. Open the project folder in VS Code,
install the project dependencies, then start `docuflow-local` from VS Code's MCP
server controls. No Microsoft work or school account, cloud endpoint, or sign-in
is required.

The server provides:

- `search_requirements`: find relevant local passages and their chunk IDs.
- `analyze_requirements`: run the complete workflow and return an answer, citations,
  and review status.

The MCP server uses non-interactive review mode so it never waits for terminal
input. It returns `needs_human_review` and `human_review_status` to the MCP client.
This is a local document-analysis server; it does not provide Microsoft Azure MCP
tools.

To run the MCP process directly for troubleshooting:

```bash
.venv/bin/python -m src.mcp_server
```

It uses stdio for MCP messages, so a quiet terminal is expected; VS Code normally
starts and manages this process for you.

## Configuration

`.env.example` lists the available settings. Copy it to `.env` to customize them:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DOCUFLOW_DOCS_DIR` | `sample_docs` | Directory of `.txt` and `.md` files. |
| `DOCUFLOW_MAX_RETRIES` | `2` | Number of retrieval/reasoning retries before escalation. |
| `DOCUFLOW_TOP_K` | `4` | Number of passages to retrieve on the first attempt. |
| `DOCUFLOW_CHUNK_SIZE` | `180` | Maximum words in a chunk. |
| `DOCUFLOW_CHUNK_OVERLAP` | `35` | Words shared between adjacent chunks. |
| `DOCUFLOW_EMBEDDING_PROVIDER` | `auto` | `auto`, `openai`, or `tfidf`. |
| `DOCUFLOW_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model. |
| `OPENAI_API_KEY` | unset | Enables OpenAI reasoning and, by default, dense embeddings. |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI reasoning model. |
| `ANTHROPIC_API_KEY` | unset | Enables Anthropic reasoning. |
| `ANTHROPIC_MODEL` | `claude-3-5-haiku-latest` | Anthropic reasoning model. |

The CLI also accepts `--docs`, `--interactive-review`, and `--auto`.

## Project layout

```text
.
├── .vscode/mcp.json       VS Code's local stdio MCP server configuration
├── sample_docs/           Example insurance requirements
├── src/
│   ├── agent.py           Offline synthesis and retry-query refinement
│   ├── cli.py             Command-line interface and review prompt
│   ├── graph.py           LangGraph nodes, guardrails, and review checkpoint
│   ├── llm.py             OpenAI/Anthropic adapters and offline response path
│   ├── logger.py          Structured workflow trace events
│   ├── mcp_server.py      Local MCP tools
│   ├── rag.py             Ingestion, embeddings, and retrieval
│   ├── schemas.py         Pydantic response and state models
│   └── tools.py           Requirement lookup and JSON validation tools
└── tests/
    └── test_eval.py       Offline retrieval, workflow, and review tests
```

## Run the tests

```bash
python -m pytest -q
```

Tests use the local TF-IDF index or mocked embedding responses. They do not
download transformer weights or call hosted APIs.

## Troubleshooting

**`ModuleNotFoundError: No module named 'src'`**
Run the command from the project directory, using `python -m src.cli ...` rather
than launching `src/cli.py` directly.

**Dense search is not active**
Set a valid `OPENAI_API_KEY` and leave `DOCUFLOW_EMBEDDING_PROVIDER=auto`, or set
the provider to `openai`. If the embedding service cannot be reached, Docuflow
logs a warning and uses TF-IDF instead.

**The CLI returns `needs_human_review: true`**
The indexed files did not provide enough grounded evidence, the response confidence
was too low, or a guardrail failed. Add or correct the relevant source document,
or have a qualified reviewer evaluate the result. Do not treat an unsupported
answer as verified.

**VS Code does not list `docuflow-local`**
Open the `docuflow-agent` project folder itself, check that `.venv` has been
created from `requirements.txt`, then reload the MCP server configuration or
restart VS Code.
