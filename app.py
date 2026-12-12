import glob
import pandas as pd
import streamlit as st
import os 

st.set_page_config(page_title="LLM Behavior Lab", page_icon="🔬", layout="wide")
st.title("🔬 LLM Behavior Lab")
st.caption("Same prompts, different models: what actually happens under the hood. "
           "Models: Gemini 3.5 Flash (Google) and gpt-oss-120b (open-weight, served by Groq).")


@st.cache_data  # read the files once, not on every click
def load(pattern):
    files = glob.glob(pattern)
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


exp1 = load("results/exp1_nondeterminism.csv")
needle = load("results/exp2a_needle_*.csv")
outlimit = load("results/exp2b_output_limit_*.csv")

@st.cache_data
def load_exp3():
    """Use the newest file for each model; prefer re-graded outcomes when available."""
    files = sorted(glob.glob("results/exp3_golden_*.csv"), key=os.path.getmtime)
    files = [f for f in files if not (f.replace(".csv", "_regraded.csv") in files)]  # skip originals that were re-graded
    newest = {}
    for f in files:
        df = pd.read_csv(f)
        if "outcome_v2" in df.columns:
            df["outcome"] = df["outcome_v2"]
        for model in df["model"].unique():
            part = df[(df["model"] == model) & (df["outcome"] != "error")]
            if len(part) or model not in newest:   # newer file wins, but never replace data with only errors
                newest[model] = df[df["model"] == model]
    return pd.concat(newest.values(), ignore_index=True) if newest else pd.DataFrame()


exp3 = load_exp3()

tab1, tab2, tab3, tab5, tab4 = st.tabs(["1 · Non-determinism", "2 · Context limits",
                                        "3 · Output limit", "4 · Golden-set eval", "🛠 Support playbook"])

# ---------------- Tab 1: non-determinism ----------------
with tab1:
    st.subheader("Does temperature 0 give the same answer every time?")
    st.write("Prompt: *Suggest one name for a new coffee shop in Berlin.* 5 runs per model and temperature.")
    if exp1.empty:
        st.info("No data yet. Run exp1_nondeterminism.py first.")
    else:
        ok = exp1[exp1["answer"].notna()].copy()
        ok["temperature"] = ok["temperature"].astype(str)
        summary = (ok.groupby(["model", "temperature"])
                     .agg(unique_answers=("answer", "nunique"),
                          median_seconds=("seconds", "median"),
                          avg_thinking_tokens=("thinking_tokens", "mean"),
                          input_tokens=("input_tokens", "first"))
                     .reset_index())

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Different answers out of 5**")
            st.bar_chart(summary, x="temperature", y="unique_answers", color="model", stack=False)
        with c2:
            st.markdown("**Median latency (seconds)**")
            st.bar_chart(summary, x="temperature", y="median_seconds", color="model", stack=False)

        st.markdown("**Summary**")
        st.dataframe(summary.round(1), hide_index=True, use_container_width=True)

        st.markdown("**Every answer, run by run**")
        answers = ok.pivot_table(index="run", columns=["model", "temperature"],
                                 values="answer", aggfunc="first")
        answers.columns = [f"{m} · temp {t}" for m, t in answers.columns]
        st.dataframe(answers, use_container_width=True)

        st.success("Finding: temperature 0 made gpt-oss fully consistent (5/5 identical) but not Gemini "
                   "(4 different answers). Gemini's hidden reasoning varied between runs, which changed the answer.")

# ---------------- Tab 2: context limits ----------------
with tab2:
    st.subheader("Can the model find one hidden fact in a long document?")
    st.write("A Wi-Fi password hidden at 10% / 50% / 90% of a generated handbook of ~2k / ~7.5k / ~30k tokens.")
    if needle.empty:
        st.info("No data yet. Run exp2_context_limits.py first.")
    else:
        needle["error"] = needle["error"].fillna("").astype(str)

        def label(row):
            if row["found"] is True or str(row["found"]) == "True":
                return "✅ found"
            e = row["error"]
            if "413" in e:
                return "⛔ 413 too large (plan limit)"
            if "503" in e:
                return "⚠️ 503 provider overloaded"
            if "429" in e:
                return "⏳ 429 quota exceeded"
            if e:
                return "🔌 other error"
            return "❌ wrong answer"

        needle["result"] = needle.apply(label, axis=1)
        needle["position"] = needle["needle_position"].map({0.1: "start (10%)", 0.5: "middle (50%)",
                                                           0.9: "end (90%)"})

        cols = st.columns(len(needle["model"].unique()))
        for col, model in zip(cols, sorted(needle["model"].unique())):
            with col:
                st.markdown(f"**{model}**")
                grid = needle[needle["model"] == model].pivot_table(
                    index="doc_words", columns="position", values="result", aggfunc="first")
                grid.index = [f"{w:,} words" for w in grid.index]
                st.dataframe(grid, use_container_width=True)

        st.markdown("**Latency grows with document size** (successful requests, median seconds)")
        lat = (needle[needle["result"] == "✅ found"]
               .groupby(["doc_words", "model"])["seconds"].median().reset_index())
        lat["doc_words"] = lat["doc_words"].astype(str)
        st.bar_chart(lat, x="doc_words", y="seconds", color="model", stack=False)

        st.success("Finding: whenever a model received the whole document, it found the fact at every position. "
                   "All failures came from limits or infrastructure: Groq's free tier allows 8,000 tokens per minute, "
                   "so a 29k-token request was rejected (413); Gemini was sometimes overloaded (503).")

# ---------------- Tab 3: output limit ----------------
with tab3:
    st.subheader("What happens when the answer is longer than max_tokens?")
    st.write("Task: *Explain how the Berlin Wall fell, at least 300 words*, with max_tokens = 100.")
    if outlimit.empty:
        st.info("No data yet.")
    else:
        show = outlimit[[c for c in ["model", "finish_reason", "answer_words", "output_tokens",
                                     "thinking_tokens", "error"] if c in outlimit.columns]]
        st.dataframe(show, hide_index=True, use_container_width=True)
        for _, r in outlimit[outlimit["answer"].notna()].iterrows():
            with st.expander(f"Answer from {r['model']} (cut off)"):
                st.write(r["answer"])
        st.success("Finding: the answer stopped mid-sentence (finish_reason = length). For reasoning models, "
                   "hidden thinking uses part of the same token budget, so even less visible text fits.")

# ---------------- Tab 5: golden-set eval ----------------
with tab5:
    st.subheader("Golden-set eval: which failures come from retrieval, and which from the model?")
    st.write("12 questions over a 40-chunk handbook (2 phrased with synonyms, 2 trap questions with no answer "
             "in the handbook), keyword retriever (top-3), 3 runs per question, retrieval scored separately.")
    if exp3.empty:
        st.info("No data yet. Run exp3_golden_set.py first.")
    else:
        ICON = {"pass": "✅ pass", "fail_retrieval": "🔍 retrieval miss",
                "fail_generation": "🧠 model error", "error": "⚠️ API error"}
        valid = exp3[exp3["outcome"] != "error"]

        # --- headline numbers ---
        cols = st.columns(len(exp3["model"].unique()) + 1)
        rq = exp3.drop_duplicates("question_id")
        rq = rq[rq["correct_chunk"].notna()]
        hits = rq["retrieval_hit"].astype(str).eq("True").sum()
        cols[0].metric("Retrieval recall@3", f"{hits}/{len(rq)}")
        for col, model in zip(cols[1:], sorted(exp3["model"].unique())):
            m = valid[valid["model"] == model]
            col.metric(f"{model} pass rate", f"{(m['outcome'] == 'pass').sum()}/{len(m)}",
                       help="API errors (e.g. 429 quota) are excluded, not counted as wrong answers.")

        # --- where do failures come from? ---
        st.markdown("**Where the failures come from**")
        counts = (valid.groupby(["model", "outcome"]).size().reset_index(name="runs"))
        counts["outcome"] = counts["outcome"].map(ICON)
        st.bar_chart(counts, x="model", y="runs", color="outcome", stack=True)

        # --- question-by-question grid ---
        st.markdown("**Every question, every run**")
        qtext = exp3.drop_duplicates("question_id").set_index("question_id")["question"]
        for model in sorted(exp3["model"].unique()):
            m = exp3[exp3["model"] == model].copy()
            m["result"] = m["outcome"].map(ICON)
            grid = m.pivot_table(index="question_id", columns="run", values="result", aggfunc="first")
            grid.columns = [f"run {c}" for c in grid.columns]
            passes = m[m["outcome"] != "error"].groupby("question_id")["outcome"].apply(
                lambda s: f"{(s == 'pass').sum()}/{len(s)}")
            grid.insert(0, "question", qtext)
            grid["pass rate"] = passes
            with st.expander(f"{model}", expanded=True):
                st.dataframe(grid, width="stretch")

        # --- retrieval check ---
        with st.expander("Retrieval check: did the retriever find the chunk with the answer?"):
            r = exp3.drop_duplicates("question_id")[["question_id", "question", "correct_chunk",
                                                     "retrieved_chunks", "retrieval_hit"]].copy()
            r["retrieval_hit"] = r["retrieval_hit"].astype(str).map(
                {"True": "✅ found", "False": "❌ missed"}).fillna("trap question")
            st.dataframe(r, hide_index=True, width="stretch")

        st.success("Finding: when the right chunk was retrieved, both models answered correctly every time. "
                   "All remaining failures came from keyword retrieval missing synonyms "
                   "(\"vacation days\" vs \"annual leave\"). On one miss, gpt-oss answered a plausible but wrong "
                   "\"Managers\", taken from an unrelated sentence, while Gemini replied NOT_FOUND.")
        st.warning("Eval lesson: 3 correct answers were first graded as failures because the answer contained an "
                   "invisible non-breaking space. Normalising the text and re-scoring the saved answers fixed it, "
                   "with no new API calls. Validate the grader, not just the model.")

# ---------------- Tab 4: support playbook ----------------
with tab4:
    st.subheader("Debugging \"the AI isn't working\": check how far the request got")
    st.markdown("""
| Signal | Layer | What it means | What to do |
|---|---|---|---|
| `getaddrinfo failed` / connection error | Network (user side) | Request never reached the provider | Check internet, VPN, proxy, firewall |
| **503** Unavailable | Provider | Servers overloaded, temporary | Retry with exponential backoff |
| **429** Resource exhausted | Account | Quota or rate limit reached | Wait, slow down, or upgrade plan |
| **413** Request too large | Plan / input size | Input exceeds the plan's limit (not necessarily the model's) | Shorten or split the document, or upgrade |
| `finish_reason = length` | Configuration | Answer hit max_tokens | Raise max_tokens, especially for reasoning models |
| Success, but wrong answer | Model behavior | The model did something unexpected | Compare models, adjust prompt, check context |
""")
    st.caption("Every row in this table came up in my own experiments.")

st.divider()
st.caption("Built by Manoj Shravanagere Eranna · github.com/01manu/llm-behavior-lab")