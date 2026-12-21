import streamlit as st

from kb_lab.embeddings import E5
from kb_lab.index import current_fingerprint, load_index, rebuild_index
from kb_lab.ollama import SYSTEM, build_context, generate, local_models
from kb_lab.retrieval import retrieval, visible_to_role
from kb_lab.scenarios import SCENARIOS
from kb_lab.settings import DEMO_ROOT, OLLAMA_MODEL, ROLE_GRANTS, SOURCE_ROOT, SUPPLEMENTAL_GROUPS, TOP_K


st.set_page_config(page_title="KB Testing Lab", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embedder():
    return E5()


def show_hits(hits, context):
    if not hits:
        st.caption("No eligible chunks in this group.")
        return
    references = {hit.chunk.chunk_id: label for label, hit in context.sources.items()}
    for hit in hits:
        chunk = hit.chunk
        label = references.get(chunk.chunk_id)
        section = chunk.headings[-1] if chunk.headings else chunk.title
        title = chunk.title if section == chunk.title else f"{chunk.title} · {section}"
        with st.expander(f"{title} · {hit.score:.3f}"):
            st.caption(f"Cosine similarity {hit.score:.4f} · {label or 'Outside context budget'}")
            st.text(f"{chunk.source_path} · lines {chunk.line_start}–{chunk.line_end}")
            if hit.via:
                st.caption(f"Linked from {', '.join(hit.via)}")
            st.code(chunk.text, language="markdown", wrap_lines=True)
            st.json({"chunk_id": chunk.chunk_id, "headings": chunk.headings, "frontmatter": chunk.metadata}, expanded=False)


st.title("KB Testing Lab")
st.caption("Local Markdown retrieval and evidence selection")

index = None
index_error = None
fingerprint = None
try:
    fingerprint = current_fingerprint()
    index = load_index()
except (ValueError, OSError) as exc:
    index_error = str(exc)

with st.sidebar:
    st.header("Lab settings")
    role = st.selectbox("Simulated role", list(ROLE_GRANTS))
    st.caption("Roles model document access for this local lab. Anyone using the lab can change roles.")
    include_drafts = st.toggle("Include drafts", value=True)
    top_k = st.slider("Primary Top-K", 1, 15, TOP_K)

    if st.button("Rebuild index", width="stretch"):
        st.session_state.pop("run", None)
        try:
            with st.spinner("Reading and embedding the local Markdown…"):
                index = rebuild_index(get_embedder())
                fingerprint = current_fingerprint()
                index_error = None
            st.success("Index rebuilt")
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            index_error = str(exc)

    ready = index is not None and index.fingerprint == fingerprint and not index_error
    if index_error:
        st.error(index_error)
    elif index is None:
        st.info("Build the index to start testing.")
    elif not ready:
        st.warning("Knowledge files changed. Rebuild the index before running a question.")
    else:
        st.caption(f"Index ready · {len(index.chunks)} chunks")

    visible = [
        chunk for chunk in index.chunks
        if chunk.metadata.get("retrieval_group") not in SUPPLEMENTAL_GROUPS
        and visible_to_role(chunk, role, include_drafts)
    ] if ready else []
    filters = {}
    with st.expander("Metadata filters"):
        st.caption("Applies to primary and related results. Supplemental references use the role and draft settings.")
        for key, label in (("domain", "Domain"), ("type", "Type"), ("owner_team", "Owner team"), ("tools", "Tool")):
            choices = set()
            for chunk in visible:
                value = chunk.metadata.get(key, [])
                choices.update(value if isinstance(value, list) else [value])
            filters[key] = st.multiselect(label, sorted(choices))

left, right = st.columns((2, 1), gap="large")
scenarios = SCENARIOS if SOURCE_ROOT == DEMO_ROOT else ()
with left:
    preset = st.selectbox("Demo scenario", ["Custom question", *[case.title for case in scenarios]])
with right:
    mode = st.radio("Mode", ["Retrieval only", "Generate answer"], horizontal=True)

case = next((case for case in scenarios if case.title == preset), None)
language = st.radio("Scenario language", ["English", "Arabic"], horizontal=True) if case else "English"
preset_text = getattr(case, "en" if language == "English" else "ar") if case else ""
question = st.text_area("Question", value=preset_text, key=f"question_{preset}_{language}", height=100)

model = None
if mode == "Generate answer":
    try:
        models = local_models()
        if models:
            default_model = models.index(OLLAMA_MODEL) if OLLAMA_MODEL in models else 0
            model = st.selectbox("Local Ollama model", models, index=default_model)
        else:
            st.warning("Ollama is running. Its local model list is empty.")
    except ValueError as exc:
        st.warning(str(exc))

inputs = (fingerprint, role, include_drafts, top_k, filters, mode, model, question)
if st.button("Run question", type="primary", disabled=not ready or not question.strip()):
    st.session_state.pop("run", None)
    try:
        with st.spinner("Retrieving evidence…"):
            results = retrieval(index, get_embedder(), question, top_k=top_k, role=role,
                                include_drafts=include_drafts, filters=filters)
            context = build_context(results)
        run = {"inputs": inputs, "results": results, "context": context, "answer": None, "error": None}
        if mode == "Generate answer":
            if model and context.sources:
                with st.spinner(f"Generating locally with {model}…"):
                    try:
                        run["answer"] = generate(model, question, context)
                    except (ValueError, OSError) as exc:
                        run["error"] = str(exc)
            else:
                run["error"] = "Generation needs an eligible local model and source evidence."
        st.session_state["run"] = run
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        st.error(str(exc))

run = st.session_state.get("run")
if ready and run and run["inputs"] == inputs:
    results, context, answer = run["results"], run["context"], run["answer"]
    retrieval_metric, generation_metric, evidence_metric = st.columns(3)
    retrieval_metric.metric("Retrieval", f"{results.elapsed * 1000:.0f} ms")
    generation_metric.metric("Generation", f"{answer.elapsed:.2f} s" if answer else "—")
    evidence_metric.metric("Chunks in context", len(context.sources))

    if answer:
        st.subheader("Generated answer")
        st.caption("Ollama selects the excerpts. The evidence below keeps the source wording and language.")
        st.text(answer.text)
        st.caption(f"{model} · {answer.status} · {answer.prompt_tokens or 0} prompt tokens · {answer.generated_tokens or 0} generated tokens")
        if answer.sources:
            with st.expander("Cited source documents", expanded=True):
                for label, hit in answer.sources.items():
                    chunk = hit.chunk
                    st.text(f"[{label}] {chunk.title} · {chunk.source_path}:{chunk.line_start}–{chunk.line_end}")
    elif run["error"]:
        st.error(run["error"])
    elif not results.all_hits:
        st.info("The current role, status and metadata filters returned no evidence.")

    supplemental_count = sum(len(group) for group in results.supplemental.values())
    primary, related, supplemental, prompt = st.tabs([
        f"Retrieved chunks ({len(results.primary)})", f"Related documents ({len(results.related)})",
        f"Supplemental references ({supplemental_count})", "LLM context",
    ])
    with primary:
        show_hits(results.primary, context)
    with related:
        show_hits(results.related, context)
    with supplemental:
        for key, title in SUPPLEMENTAL_GROUPS.items():
            st.subheader(title)
            show_hits(results.supplemental.get(key, []), context)
    with prompt:
        st.caption("Evidence sent to Ollama." if answer else "Context preview for the current question.")
        if context.text:
            st.code(context.text, language=None, wrap_lines=True)
            with st.expander("System prompt"):
                st.code(SYSTEM, language=None, wrap_lines=True)
        else:
            st.caption("No context for this run.")
