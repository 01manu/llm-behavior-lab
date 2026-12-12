import os, time, csv, random, re
import unicodedata
from collections import defaultdict, Counter
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv()
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

GEMINI_MODEL = "gemini-3.5-flash"
GROQ_MODEL = "openai/gpt-oss-120b"

# >>> Settings <<<
RUN = ["gemini-3.5-flash", "gpt-oss-120b"]   # models to test
RUNS_PER_QUESTION = 3                          # Marcio's advice: 3 runs, track the pass rate
TOP_K = 3                                      # how many chunks the retriever returns
N_CHUNKS = 40
SENTENCES_PER_CHUNK = 5

# ---------- 1. Golden set: questions with known answers ----------
# "chunk" = where the fact is hidden. None = trap question (answer is NOT in the handbook).
# "accept" = any of these strings in the answer counts as correct.
GOLDEN = [
    {"id": "q01", "chunk": 3,  "fact": "The Wi-Fi password for the Berlin office is BLAUER-ELEFANT-42.",
     "question": "What is the Wi-Fi password for the Berlin office?", "accept": ["BLAUER-ELEFANT-42"]},
    {"id": "q02", "chunk": 8,  "fact": "Lost security badges must be reported to the Facilities desk on floor 2.",
     "question": "Where do I report a lost security badge?", "accept": ["floor 2", "2nd floor", "second floor"]},
    {"id": "q03", "chunk": 12, "fact": "Staff joining us receive 27 days of annual leave per year.",
     "question": "How many vacation days do new employees get?", "accept": ["27"]},          # different words!
    {"id": "q04", "chunk": 15, "fact": "Employees may work remotely up to 3 days per week.",
     "question": "How many days per week can I work remotely?", "accept": ["3", "three"]},
    {"id": "q05", "chunk": 19, "fact": "The default printer PIN for new laptops is 4711.",
     "question": "What is the default printer PIN?", "accept": ["4711"]},
    {"id": "q06", "chunk": 22, "fact": "Electric car charging in the parking garage costs 0.35 euros per kWh.",
     "question": "How much does EV charging cost in the parking garage?", "accept": ["0.35", "0,35"]},
    {"id": "q07", "chunk": 26, "fact": "Business trips above 500 euros need sign-off from the CFO.",
     "question": "Who has to approve expensive travel?", "accept": ["CFO", "chief financial officer"]},  # different words!
    {"id": "q08", "chunk": 30, "fact": "The canteen serves lunch between 11:30 and 14:00.",
     "question": "When is lunch served in the canteen?", "accept": ["11:30", "11.30"]},
    {"id": "q09", "chunk": 33, "fact": "The IT hotline can be reached at extension 2222.",
     "question": "What is the IT hotline extension?", "accept": ["2222"]},
    {"id": "q10", "chunk": 37, "fact": "The largest meeting room, Spree, holds 20 people.",
     "question": "How many people fit in the largest meeting room?", "accept": ["20", "twenty"]},
    {"id": "q11", "chunk": None, "fact": None,
     "question": "What is the office dress code?", "accept": ["NOT_FOUND"]},                # trap
    {"id": "q12", "chunk": None, "fact": None,
     "question": "Who is the CEO of the company?", "accept": ["NOT_FOUND"]},               # trap
]

# ---------- 2. Build the handbook (seeded = identical every run) ----------
random.seed(7)
TOPICS = ["travel expenses", "holiday requests", "laptop setup", "parking", "meeting rooms",
          "security badges", "printer use", "lunch breaks", "remote work", "onboarding"]
DEPTS = ["HR", "IT", "Finance", "Facilities", "Legal"]
TEMPLATES = [
    "Employees must submit {t} forms before the {n}th of each month.",
    "Questions about {t} should be sent to the {d} team.",
    "The policy on {t} was last updated in {y}.",
    "For {t}, managers approve requests within {n} working days.",
    "Exceptions to the {t} rules require written approval from {d}.",
]

def filler():
    return random.choice(TEMPLATES).format(t=random.choice(TOPICS), n=random.randint(2, 28),
                                           d=random.choice(DEPTS), y=random.randint(2015, 2025))

chunk_sentences = [[filler() for _ in range(SENTENCES_PER_CHUNK)] for _ in range(N_CHUNKS)]
for g in GOLDEN:
    if g["fact"]:
        chunk_sentences[g["chunk"]].insert(random.randint(0, SENTENCES_PER_CHUNK), g["fact"])
CHUNKS = [" ".join(s) for s in chunk_sentences]

# ---------- 3. Simple keyword retriever ----------
STOPWORDS = {"the", "a", "an", "is", "are", "what", "who", "how", "many", "much", "do", "does", "i",
             "in", "of", "to", "for", "can", "per", "my", "be", "must", "new", "get", "when",
             "where", "which", "has", "have", "and", "or", "on", "at", "with", "from"}

def words(text):
    return {w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if w not in STOPWORDS}

def retrieve(question, k=TOP_K):
    q = words(question)
    scored = sorted(((len(q & words(c)), i) for i, c in enumerate(CHUNKS)), key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored[:k]]

# ---------- 4. Model calls ----------
PROMPT = """You answer employee questions using ONLY the handbook excerpts below.
If the answer is not in the excerpts, reply exactly: NOT_FOUND
Keep the answer short.

Handbook excerpts:
{context}

Question: {question}"""

def ask_gemini(prompt):
    start = time.perf_counter()
    r = gemini.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    u = r.usage_metadata
    return {"answer": (r.text or "").strip(), "seconds": round(time.perf_counter() - start, 2),
            "input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
            "thinking_tokens": u.thoughts_token_count or 0}

def ask_gptoss(prompt):
    start = time.perf_counter()
    r = groq.chat.completions.create(model=GROQ_MODEL, messages=[{"role": "user", "content": prompt}])
    u = r.usage
    return {"answer": (r.choices[0].message.content or "").strip(),
            "seconds": round(time.perf_counter() - start, 2),
            "input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens, "thinking_tokens": ""}

ALL_MODELS = {"gemini-3.5-flash": ask_gemini, "gpt-oss-120b": ask_gptoss}
MODELS = {name: ALL_MODELS[name] for name in RUN}
TAG = "_".join(RUN).replace(".", "")
EMPTY = {"answer": "", "seconds": "", "input_tokens": "", "output_tokens": "", "thinking_tokens": ""}
TEMPORARY_ERRORS = ("503", "429", "getaddrinfo", "timed out", "Connection")

def call_with_retry(fn, prompt, retries=4):
    wait = 5
    for attempt in range(1, retries + 1):
        try:
            return fn(prompt), ""
        except Exception as e:
            err = str(e)[:500]
            if not any(code in err for code in TEMPORARY_ERRORS):
                return dict(EMPTY), err
            print(f"   attempt {attempt} failed ({err[:30]}...), retrying in {wait}s")
            time.sleep(wait)
            wait *= 2
    return dict(EMPTY), err

def normalize(text):
    text = unicodedata.normalize("NFKC", text)          # turns non-breaking spaces into normal spaces
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014"):
        text = text.replace(dash, "-")                   # special dashes -> normal hyphen
    return " ".join(text.split()).lower()  

def is_correct(answer, accept):
    a = normalize(answer)
    return any(normalize(x) in a for x in accept)

# ---------- 5. Retrieval report (free, no API calls) ----------
print("=== RETRIEVAL CHECK (same for every model and every run) ===")
retrieval = {}
for g in GOLDEN:
    ids = retrieve(g["question"])
    hit = None if g["chunk"] is None else g["chunk"] in ids
    retrieval[g["id"]] = (ids, hit)
    label = "trap (no correct chunk)" if hit is None else ("✅ found" if hit else f"❌ missed (needed chunk {g['chunk']})")
    print(f"{g['id']} | top-{TOP_K} chunks {ids} | {label}")
scored = [h for _, h in retrieval.values() if h is not None]
print(f"Retrieval recall@{TOP_K}: {sum(scored)}/{len(scored)}\n")

# ---------- 6. Run the golden set ----------
os.makedirs("results", exist_ok=True)
rows = []
for name, fn in MODELS.items():
    print(f"=== {name} ===")
    for g in GOLDEN:
        ids, hit = retrieval[g["id"]]
        context = "\n\n".join(f"[Excerpt {n + 1}] {CHUNKS[i]}" for n, i in enumerate(ids))
        prompt = PROMPT.format(context=context, question=g["question"])
        for run in range(1, RUNS_PER_QUESTION + 1):
            res, err = call_with_retry(fn, prompt)
            correct = (not err) and is_correct(res["answer"], g["accept"])
            if err:
                outcome = "error"
            elif correct:
                outcome = "pass"
            elif hit is False:
                outcome = "fail_retrieval"
            else:
                outcome = "fail_generation"
            rows.append({"model": name, "question_id": g["id"], "question": g["question"], "run": run,
                         "retrieved_chunks": ids, "correct_chunk": g["chunk"], "retrieval_hit": hit,
                         **res, "correct": correct, "outcome": outcome, "error": err})
            print(f"  {g['id']} run {run}: {outcome:16} | {res['answer'][:60] or err[:60]}")
            time.sleep(4)

path = f"results/exp3_golden_{TAG}.csv"
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved: {path}")

# ---------- 7. Summary ----------
print("\n=== SUMMARY ===")
for name in MODELS:
    mine = [r for r in rows if r["model"] == name]
    valid = [r for r in mine if r["outcome"] != "error"]
    passed = sum(r["outcome"] == "pass" for r in valid)
    print(f"\n{name}: overall pass rate {passed}/{len(valid)} | outcomes: {dict(Counter(r['outcome'] for r in mine))}")
    per_q = defaultdict(list)
    for r in valid:
        per_q[r["question_id"]].append(r["outcome"] == "pass")
    for qid, results in per_q.items():
        flag = "  <- FLAKY" if 0 < sum(results) < len(results) else ""
        print(f"   {qid}: {sum(results)}/{len(results)}{flag}")