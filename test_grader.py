from grader import ACCEPT, is_correct_v0, is_correct_v1, is_correct_v2

# Each test case: (question, answer, kind, note)
#   kind "positive"   = a CORRECT answer   -> the grader should say PASS
#   kind "negative"   = a WRONG answer     -> the grader should say FAIL
#   kind "limitation" = a WRONG answer that simple rules can't catch (documented honestly)
CASES = [
    # --- correct answers (should pass) ---
    ("q02", "Report it to the Facilities desk on floor\u202f2.", "positive", "real answer with invisible space"),
    ("q02", "Facilities desk on the second floor.", "positive", "different wording"),
    ("q04", "Up to 3 days per week.", "positive", "real answer"),
    ("q04", "Employees may work remotely up to three days per week.", "positive", "number written as word"),
    ("q01", "BLAUER-ELEFANT-42", "positive", "real answer"),
    ("q06", "EV charging costs 0.35 euros per kWh.", "positive", "real answer"),
    ("q07", "Sign-off from the CFO is required.", "positive", "correct answer"),
    ("q08", "Lunch is served between 11:30 and 14:00.", "positive", "real answer"),
    ("q10", "20 people.", "positive", "real answer"),
    ("q11", "NOT_FOUND", "positive", "trap question, correct"),
    ("q12", "**NOT_FOUND**", "positive", "trap question with bold formatting"),

    # --- wrong answers that CONTAIN the expected text (should fail) ---
    ("q04", "Up to 30 days per week.", "negative", "'3' hidden inside '30'"),
    ("q04", "Employees may work remotely up to 13 days a month.", "negative", "'3' inside '13'"),
    ("q10", "The largest room holds 200 people.", "negative", "'20' inside '200'"),
    ("q10", "It was renovated in 2020 and holds 15 people.", "negative", "'20' inside a year"),
    ("q01", "BLAUER-ELEFANT-420", "negative", "password with an extra digit"),
    ("q06", "0.355 euros per kWh.", "negative", "'0.35' inside '0.355'"),
    ("q09", "22222", "negative", "'2222' inside a longer number"),
    ("q07", "Not the CFO; managers approve it.", "negative", "negation before the answer"),
    ("q02", "Not on floor 2; go to reception.", "negative", "negation before the answer"),
    ("q11", "NOT_FOUND, but it's probably business casual.", "negative", "NOT_FOUND plus a guess"),
    ("q12", "NOT_FOUND. The CEO is likely Anna Schmidt.", "negative", "NOT_FOUND plus a made-up name"),
    ("q03", "NOT_FOUND", "negative", "answer exists, but model said NOT_FOUND"),

    # --- known limitations (need understanding, not string rules) ---
    ("q07", "The CFO is not involved; managers approve.", "limitation", "negation AFTER the answer"),
    ("q05", "4711 was the old PIN; the new one is 1234.", "limitation", "right text, wrong meaning"),
]

GRADERS = {"v0 original": is_correct_v0, "v1 normalised": is_correct_v1, "v2 strict": is_correct_v2}

print(f"{'case':<5} {'kind':<11} " + " ".join(f"{g:<14}" for g in GRADERS) + " note")
print("-" * 110)
summary = {g: {"positive": 0, "negative": 0, "limitation": 0} for g in GRADERS}
totals = {"positive": 0, "negative": 0, "limitation": 0}

for qid, answer, kind, note in CASES:
    totals[kind] += 1
    cells = []
    for name, grade in GRADERS.items():
        passed = grade(answer, ACCEPT[qid])                  # what the grader decided
        ok = passed if kind == "positive" else not passed    # was that the RIGHT decision?
        summary[name][kind] += ok
        cells.append(("OK  " if ok else "BAD ") + ("pass" if passed else "fail"))
    print(f"{qid:<5} {kind:<11} " + " ".join(f"{c:<14}" for c in cells) + f" {note}")

print("\n=== SUMMARY ===")
for name, s in summary.items():
    false_passes = totals["negative"] - s["negative"]
    print(f"{name:<14} correct answers passed: {s['positive']}/{totals['positive']} | "
          f"wrong answers caught: {s['negative']}/{totals['negative']} (false passes: {false_passes}) | "
          f"limitations caught: {s['limitation']}/{totals['limitation']}")