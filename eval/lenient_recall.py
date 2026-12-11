"""Lenient fact matching: numbers and over/under must match exactly, other words by coverage."""
import re

NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
             "fifteen": 15, "sixteen": 16, "twenty": 20, "thirty": 30}
SYN = {"exceeds": "over", "exceed": "over", "exceeding": "over", "longer": "over",
       "above": "over", "greater": "over", "below": "under", "less": "under", "fewer": "under"}
STOP = set("a an the of to in on for and or is are was were be by with that this it its as at "
           "from into per any only may must can than".split())
DIRECTION = {"over", "under"}


def _stem(word):
    for suf in ("ing", "ed", "al", "ly", "s"):
        if len(word) > len(suf) + 2 and word.endswith(suf):
            word = word[: -len(suf)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokens(text):
    t = (text or "").lower()
    t = t.replace("\u2019", "").replace("'", "").replace("\u2011", "-").replace("*", "")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    out = []
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", t):
        if w in NUM_WORDS:
            w = str(NUM_WORDS[w])
        w = SYN.get(w, w)
        if w in STOP:
            continue
        out.append(w if w[0].isdigit() else _stem(w))
    return out


def fact_present_lenient(fact, answer, min_cov=0.75):
    f = tokens(fact)
    a = set(tokens(answer))
    if not f:
        return True
    must = [w for w in f if w[0].isdigit() or w in DIRECTION]
    if any(w not in a for w in must):
        return False
    return sum(1 for w in f if w in a) / len(f) >= min_cov


def recall_lenient(expected, answer):
    if not expected:
        return 1.0
    return sum(1 for e in expected if fact_present_lenient(e, answer)) / len(expected)
