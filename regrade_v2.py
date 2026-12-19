import csv
from collections import Counter
from grader import ACCEPT, is_correct_v1, is_correct_v2

SRC = "results/exp3_golden_gemini-35-flash_gpt-oss-120b_regraded.csv"
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))

changed = 0
for r in rows:
    if r["outcome"] == "error":
        r["outcome_v3"] = "error"
        continue
    v1 = is_correct_v1(r["answer"], ACCEPT[r["question_id"]])
    v2 = is_correct_v2(r["answer"], ACCEPT[r["question_id"]])
    if v2:
        r["outcome_v3"] = "pass"
    elif r["retrieval_hit"] == "False":
        r["outcome_v3"] = "fail_retrieval"
    else:
        r["outcome_v3"] = "fail_generation"
    if v1 != v2:
        changed += 1
        print(f"DIFFERENT: {r['model']} {r['question_id']} run {r['run']} | v1={v1} v2={v2} | {r['answer'][:70]}")

out = SRC.replace("_regraded.csv", "_regraded_v2.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\n{changed} answers graded differently by v2. Saved: {out}\n")
for model in sorted({r["model"] for r in rows}):
    mine = [r for r in rows if r["model"] == model and r["outcome_v3"] != "error"]
    print(f"{model}: pass rate {sum(r['outcome_v3'] == 'pass' for r in mine)}/{len(mine)} | "
          f"{dict(Counter(r['outcome_v3'] for r in mine))}")