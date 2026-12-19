import re
import unicodedata

# The correct answers for each golden-set question (one place, used by every script)
ACCEPT = {
    "q01": ["BLAUER-ELEFANT-42"], "q02": ["floor 2", "2nd floor", "second floor"], "q03": ["27"],
    "q04": ["3", "three"], "q05": ["4711"], "q06": ["0.35", "0,35"], "q07": ["CFO", "chief financial officer"],
    "q08": ["11:30", "11.30"], "q09": ["2222"], "q10": ["20", "twenty"], "q11": ["NOT_FOUND"], "q12": ["NOT_FOUND"],
}

# Words that flip the meaning when they come just before the answer ("NOT the CFO")
NEGATIONS = {"not", "no", "never", "neither", "nor", "except", "without"}


def normalize(text):
    """Make text comparable: remove invisible differences (non-breaking spaces,
    special dashes and quotes), squeeze extra spaces, and lowercase everything."""
    text = unicodedata.normalize("NFKC", text or "")
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014"):
        text = text.replace(dash, "-")
    text = text.replace("\u2019", "'")
    return " ".join(text.split()).lower()


# ---------- v0: the ORIGINAL grader ----------
# "Is the expected text anywhere inside the answer?" (no cleaning)
def is_correct_v0(answer, accept):
    return any(x.lower() in (answer or "").lower() for x in accept)


# ---------- v1: the FIRST FIX ----------
# Same check, but after cleaning invisible characters.
def is_correct_v1(answer, accept):
    a = normalize(answer)
    return any(normalize(x) in a for x in accept)


# ---------- v2: the STRICT grader ----------
def _is_number(s):
    """True for things like '3', '0.35', '11:30'."""
    return re.fullmatch(r"[\d.,:]+", s) is not None


def _pattern(expected):
    """Build a search rule that only matches the expected value as a WHOLE number or word."""
    e = re.escape(expected)
    if _is_number(expected):
        # '3' must not match inside '30', '13' or '2023'; '0.35' not inside '0.355'
        return rf"(?<![\d])(?<![\d][.,]){e}(?![\d])(?![.,]\d)"
    # words: 'blauer-elefant-42' must not match inside 'blauer-elefant-420'
    return rf"(?<![\w-]){e}(?![\w-])"


def _negated(a, start):
    """Look at the 3 words just BEFORE the match. Is one of them a negation?"""
    words = re.findall(r"[a-z']+", a[max(0, start - 30):start])[-3:]
    return any(w in NEGATIONS or w.endswith("n't") for w in words)


def is_correct_v2(answer, accept):
    a = normalize(answer)

    # Rule 1 - trap questions: the answer must be ONLY "NOT_FOUND" (nothing else added)
    if [x.upper() for x in accept] == ["NOT_FOUND"]:
        return re.sub(r"[^a-z_]", "", a) == "not_found"

    # Rule 2 - real questions: saying NOT_FOUND is wrong
    if "not_found" in a:
        return False

    # Rule 3 - the expected value must appear as a whole number/word, and not be negated
    for x in accept:
        for m in re.finditer(_pattern(normalize(x)), a):
            if not _negated(a, m.start()):
                return True
    return False