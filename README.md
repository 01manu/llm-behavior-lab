# LLM Behavior Lab

**🔗 Live dashboard:** https://llm-behavior-lab-manoj.streamlit.app

Why does the same prompt give different answers? Why does a long document "get ignored"?
Why is a model fast today and slow tomorrow? This project tests these questions by sending
identical prompts to models from different providers, logging every answer, token count,
latency and error, and explaining the results in plain language.

**Models tested**
- **Gemini 3.5 Flash** (Google, closed model, called directly via the Gemini API)
- **gpt-oss-120b** (OpenAI open-weight model, served by the inference provider Groq)

## Experiments

| # | Experiment | Status |
|---|---|---|
| 1 | Non-determinism: same prompt, repeated runs, temperature 0 vs 1.0 | ✅ Done |
| 2 | Context limits: a hidden fact in a long document, plus output truncation | ✅ Done |
| 3 | Tool calling: does the model pick the right tool? | ⏳ Planned |
| 4 | Prompt sensitivity and system prompts | ⏳ Planned |
| 5 | Hallucination on made-up facts | ⏳ Planned |

---

## Finding 1: Temperature 0 is not the same as "deterministic"

**Setup:** Same prompt ("Suggest one name for a new coffee shop in Berlin"), 5 runs each at
temperature 0 and 1.0. Data: `results/exp1_nondeterminism.csv`

| | Gemini 3.5 Flash | gpt-oss-120b |
|---|---|---|
| Unique answers at temp 0 | 4 / 5 | 1 / 5 |
| Unique answers at temp 1.0 | 5 / 5 | 3 / 5 |
| Median latency | ~3.8 s | ~0.46 s |
| Input tokens for the same prompt | 18 | 88 |
| Hidden reasoning tokens | 409–748 per run (~99% of output) | included in output (68–86 total) |

**What I learned**
- Temperature 0 made gpt-oss fully consistent (identical answer and identical token count in 5/5 runs),
  but not Gemini. Gemini's hidden thinking varied from 409 to 748 tokens per run, so it reasoned
  differently each time, which led to different answers.
- Hidden reasoning dominates cost: Gemini used ~100 thinking tokens per visible answer token.
- The same prompt counted as 18 vs 88 input tokens, because gpt-oss wraps the message in a chat
  template with system instructions.
- One Gemini request took 49 s instead of ~4 s. Averages hide outliers like this, so I report medians.

## Finding 2: "The AI ignored my document" has several different causes

**Setup:** A generated company handbook (seeded, so it is identical on every run) with one hidden fact
(a Wi-Fi password), placed at 10% / 50% / 90% of the text, at ~2k / ~7.5k / ~30k tokens.
Part B: a 300-word task with `max_tokens=100`. Data: `results/exp2a_needle_*.csv`, `results/exp2b_output_limit_*.csv`

| Size | Gemini 3.5 Flash | gpt-oss-120b (Groq free tier) |
|---|---|---|
| ~2k tokens | ✅ 3/3 found | ✅ 3/3 found |
| ~7.5k tokens | ✅ 3/3 found | ✅ 3/3 found |
| ~30k tokens | ✅ 1/1 found; 2 runs failed with 503 (provider overloaded) | ⛔ 413: free tier allows 8,000 tokens per minute; request was 29,191 tokens |

## Finding 3: Most "wrong answers" were retrieval or grading problems, not the model
**Setup:** A golden set of 12 questions over a 40-chunk handbook: 8 with matching wording, 2 using
synonyms ("vacation days" vs "annual leave"), and 2 trap questions whose answer is not in the handbook.
Simple keyword retriever (top-3 chunks), 3 runs per question, retrieval scored separately from the answer.
Method inspired by a practitioner's advice: rerun a fixed question set and track pass rates, not single runs.
Data: `results/exp3_golden_*.csv`

| | Gemini 3.5 Flash | gpt-oss-120b |
|---|---|---|
| Retrieval recall@3 | 8/10 | 8/10 |
| Pass rate | 17/23 (13 runs lost to 429 quota errors) | 30/36 |
| Failures caused by the model | 0 | 0 |
| Failures caused by retrieval | 6 | 6 |
| Trap questions answered NOT_FOUND | not tested (quota) | 6/6 |

**What I learned**
- **Keyword retrieval misses synonyms.** Both misses were the questions phrased differently from the handbook.
  This is why production RAG uses embeddings and re-ranking.
- **A retrieval miss can turn into a confident wrong answer.** For "Who has to approve expensive travel?",
  Gemini replied NOT_FOUND, while gpt-oss answered "Managers": plausible, but taken from an unrelated
  filler sentence it was given. The model didn't invent facts; it trusted the wrong evidence.
- **My grader produced a false alarm.** gpt-oss answered "Facilities desk on floor 2" correctly, but the
  check failed because the answer contained an invisible non-breaking space. After normalising the text
  (Unicode NFKC, whitespace, dashes) and re-scoring the saved answers, with no new API calls, all 3 runs passed.
  **Lesson: validate the eval itself, not just the model.**
- **No flaky questions:** with grounded, factual questions, all 3 runs gave the same outcome. In Experiment 1,
  variation appeared on an open, creative task instead.
- **Errors are kept separate from failures:** 13 Gemini runs hit the free-tier quota (429) and were excluded
  from the pass rate instead of being counted as wrong answers.

**Limits:** Small golden set, a simple string-matching grader, and Gemini's trap questions untested.
Next steps: embedding-based retrieval, LLM-as-judge grading, and completing the Gemini run.

**What I learned**
- Whenever a model received the full document, it found the fact, at every position.
  No "lost in the middle" effect up to ~30k tokens.
- Every failure came from limits or infrastructure, not from the models' reading:
  - **413** was a *plan* limit (tokens per minute), not the model's context window. The HTTP code says
    "too large", but the error type inside says `rate_limit_exceeded`, so always read the message.
  - **503**: Gemini's servers were overloaded. Retrying with exponential backoff recovered one request.
  - **429**: free-tier quota used up. A retry after 5 s succeeded.
  - **Network error (DNS, `getaddrinfo failed`)**: the request never left my laptop.
- **Output limit:** with `max_tokens=100`, gpt-oss stopped mid-answer after 52 and 37 words in two runs
  (`finish_reason=length`); roughly 30–50 of the 100 tokens went to hidden reasoning.
- **Latency grows with input size:** Gemini took ~2–4 s at 2k tokens but ~18 s at 30k, for the same 10-token answer.
- **Task type changes thinking:** finding a fact used 88–203 thinking tokens; naming a coffee shop used 409–748.
- **Tokenizers differ:** the same 6,000-word text was ~7,690 tokens for Gemini vs ~7,370 for gpt-oss,
  so "price per token" is not directly comparable across providers.

---

## 🛠 Support playbook: "the AI isn't working"

Check how far the request got, in this order:

| Signal | Layer | Meaning | What to do |
|---|---|---|---|
| `getaddrinfo failed` / timeout | Network (user side) | Request never reached the provider | Check internet, VPN, proxy, firewall |
| **503** Unavailable | Provider | Servers overloaded, temporary | Retry with exponential backoff |
| **429** Resource exhausted | Account | Quota or rate limit reached | Wait, slow down, or upgrade plan |
| **413** Request too large | Plan / input size | Input exceeds the plan's limit (not necessarily the model's) | Shorten or split the document, or upgrade |
| `finish_reason = length` | Configuration | Answer hit `max_tokens` | Raise `max_tokens`, especially for reasoning models |
| Success, but wrong answer | Model behavior | The model did something unexpected | Compare models, adjust prompt, check context |

Every row in this table came up in my own experiments.

## Limits
Small samples (5 runs per setting, one document per size and position). These are observations,
not general rules. The 503s at ~30k tokens could be bad timing or size-related; I can't tell yet.

---

## Run it yourself

```bash
git clone https://github.com/01manu/llm-behavior-lab.git
cd llm-behavior-lab
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your own keys (never commit it):
```
GEMINI_API_KEY=...
GROQ_API_KEY=...
```

```bash
python exp1_nondeterminism.py     # Experiment 1
python exp2_context_limits.py     # Experiment 2 (choose models in the RUN list)
streamlit run app.py              # Dashboard (reads results/, no API keys needed)
```

## Project structure
```
exp1_nondeterminism.py   # Experiment 1: temperature and repeated runs
exp2_context_limits.py   # Experiment 2: hidden fact in long documents + output limit, with retry/backoff
app.py                   # Streamlit dashboard
results/                 # Raw CSV results (the evidence behind every finding)
```

*Built by Manoj Shravanagere Eranna · [GitHub](https://github.com/01manu) · [LinkedIn](https://linkedin.com/in/manoj-se)*
*Built by Manoj Shravanagere Eranna · [GitHub](https://github.com/01manu) · [LinkedIn](https://linkedin.com/in/manoj-se)*
