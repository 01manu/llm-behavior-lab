import csv, unicodedata
from collections import Counter, defaultdict

ACCEPT = {
    "q01": ["BLAUER-ELEFANT-42"], "q02": ["floor 2", "2nd floor", "second floor"], "q03": ["27"],
    "q04": ["3", "three"], "q05": ["4711"], "q06": ["0.35", "0,35"], "q07": ["CFO", "chief financial officer"],
    "q08": ["11:30", "11.30"], "q09": ["2222"], "q10": ["20", "twenty"], "q11": ["NOT_FOUND"], "q12": ["NOT_FOUND"],
}

def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014"):
        text = text.replace(dash, "-")
    return " ".join(text.split()).lower()

SRC = "results/exp3_golden_gemini-35-flash_gpt-oss-120b.csv"
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
changed = 0
for r in rows:
    if r["outcome"] == "error":
        r["outcome_v2"] = "error"
        continue
    correct = any(normalize(x) in normalize(r["answer"]) for x in ACCEPT[r["question_id"]])
    if correct:
        r["outcome_v2"] = "pass"
    elif r["retrieval_hit"] == "False":
        r["outcome_v2"] = "fail_retrieval"
    else:
        r["outcome_v2"] = "fail_generation"
    if r["outcome_v2"] != r["outcome"]:
        changed += 1
        print(f"CHANGED {r['model']} {r['question_id']} run {r['run']}: {r['outcome']} -> {r['outcome_v2']}")

out = SRC.replace(".csv", "_regraded.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"\n{changed} results changed. Saved: {out}\n")

for model in sorted({r["model"] for r in rows}):
    mine = [r for r in rows if r["model"] == model and r["outcome_v2"] != "error"]
    passed = sum(r["outcome_v2"] == "pass" for r in mine)
    print(f"{model}: pass rate {passed}/{len(mine)} | {dict(Counter(r['outcome_v2'] for r in mine))}")