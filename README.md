# KB Testing Lab

A local Streamlit app for testing Markdown retrieval and inspecting which evidence an Ollama model selects for an answer. The bundled demo is a fictional paper-craft workshop with English source pages and English and Arabic test questions.

## Quick start

Use Python 3.13 and run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
& $python -m pip install -r requirements.txt
& $python -m kb_lab.cli prepare-model
& $python -m kb_lab.cli rebuild
& $python -m streamlit run app.py
```

Open `http://127.0.0.1:8501` and select a demo scenario or enter a question. **Retrieval only** runs without Ollama. The interface shows cosine scores, source text and line ranges, metadata, related documents, supplemental references, the exact evidence context, and timings. Use **Rebuild index** after changing the corpus.

The install and model preparation commands download dependencies and the pinned `intfloat/multilingual-e5-small` snapshot. Indexing and queries run locally. Streamlit listens on loopback with usage telemetry disabled. [Embedding model card](https://huggingface.co/intfloat/multilingual-e5-small)

## Optional local generation

Install Ollama and have a local text model available. The default recommendation is `qwen2.5:1.5b`, an approximately 986 MB download. Start Ollama on loopback with cloud features disabled. [Model card](https://ollama.com/library/qwen2.5:1.5b) · [Ollama local setup](https://docs.ollama.com/faq#how-do-i-disable-ollama-s-cloud-features)

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

Use a separate terminal for `ollama pull qwen2.5:1.5b` if you choose to download the model. If Ollama runs on another local port, set `KB_OLLAMA_PORT` in the terminal where you start Streamlit.

Select **Generate answer** and an installed model. Ollama picks source IDs and the app displays the corresponding excerpts verbatim with their Markdown paths and line ranges. English excerpts stay in English when selected for an Arabic question. Review the selected evidence for relevance and completeness.

## How it works

| Stage | Behavior |
| --- | --- |
| Ingestion | PyYAML reads frontmatter from Markdown inside `knowledge-base/`. A Markdown parser and the E5 tokenizer split documents by headings, blocks, and token budget. |
| Indexing | Sentence Transformers applies E5's `passage: ` and `query: ` prefixes. NumPy stores normalized vectors and chunk metadata in one local snapshot. |
| Retrieval | NumPy ranks by cosine similarity. Primary Top-K, metadata filters, draft visibility, and simulated role grants are configurable. Related documents expand through one hop of `related_documents`. Supplemental groups are ranked separately. |
| Generation | The local Ollama server receives a bounded evidence context and returns excerpt IDs for an extractive answer. |

The role selector simulates document access with path grants in `kb_lab/settings.py`. Anyone using the app can change roles. `owner_team` is an optional metadata filter. Supplemental references use the role and draft settings. The local index stores source text and metadata, so keep `.lab-data/` on the same trust boundary as the source corpus.

## Use your own corpus

Set `KB_SOURCE_ROOT` to a directory **outside the Git checkout** that contains `knowledge-base/`. Indexing reads the corpus in place. Each document needs YAML fields `id`, `title`, `owner_team`, `domain`, `type`, and `status`. Optional string lists `tools` and `related_documents` support filtering and linked retrieval. Optional `retrieval_group` assigns separate reference results. The demo defines `background` and `glossary` in `kb_lab/settings.py`.

## Run demo checks

```powershell
$env:PYTHONUTF8 = '1'
& $python -m kb_lab.cli evaluate --top-k 5
& $python -m kb_lab.cli ask paper-plane
& $python -m kb_lab.cli ask corner-bookmark --language ar
```

`evaluate` checks expected retrieval results and filters independently of Ollama. `ask` makes a real local inference request and prints the selected evidence and timing. Run the checks with the default demo source.
