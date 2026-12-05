# choose.py: picks one reading per line from TrOCR's top guesses,
# choosing the combination where the most steps agree, then labels each step
from itertools import product
from fix_equals import fix_equals, solve_step
import re


# gets all the readable options for one line and their solutions
def readable_options(guesses):
    """turn TrOCR's guesses for one line into (text, x values) options sympy can solve"""
    options = []
    for rank, g in enumerate(guesses):
        text = fix_equals(g.replace(" ", "").replace("X", "x"))
        if text.count("x") != 1 or re.search(r"x\d", text):
            continue  # a step here has exactly one x, and never a digit right after it (like x49)
        sols = solve_step(text)
        if sols and text not in [o[0] for o in options]:
            options.append((text, sols, rank))  # rank 0 = TrOCR's top guess
    return options


def choose_and_label(all_guesses):
    """all_guesses: one list of guesses per line. returns (chosen text, label) per line"""
    per_line = [readable_options(g) for g in all_guesses]
    readable = [i for i, opts in enumerate(per_line) if opts]  # lines with at least one usable guess

    best, best_score = None, None
    for combo in product(*[per_line[i] for i in readable]):  # every way to pick one guess per line
        agree = sum(combo[k][1] == combo[k + 1][1] for k in range(len(combo) - 1))  # neighbor steps that match
        score = (agree, -sum(c[2] for c in combo))  # most agreement first, then highest-ranked guesses
        if best_score is None or score > best_score:
            best, best_score = combo, score

    results = [(all_guesses[i][0] if all_guesses[i] else "", "OCR error (could not read as an equation)")
               for i in range(len(all_guesses))]
    prev = None
    for i, (text, sols, rank) in zip(readable, best or []):
        if prev is None and i > 0:
            # NEW: the lines before this one (including the problem itself) couldn't be read,
            # so there is nothing to check this step against. Don't call it OK; flag it for review.
            label = "UNVERIFIED (earlier step unreadable, needs review)"
        elif prev is None or sols == prev:
            label = "OK" if rank == 0 else f"OK (misread fixed, used guess #{rank + 1})"
        else:
            label = "STUDENT error (does not follow from previous step)"
        results[i] = (text, label)
        prev = sols
    return results


if __name__ == "__main__":
    tests = {
        "5.jpeg student error (x-5=3 -> x=-2)": [["x-6=3", "x-5=3"], ["x=-2", "x--2"]],
        "7.jpeg student error (3x-9=0 -> 3x=-9 -> x=-3)": [["3x-)50", "3x-9=0"], ["3x--", "3x=-9"], ["x=-3"]],
        "10.jpg correct, misreads (2x+4=10 -> 2x=6 -> x=3)": [["2x-4=10", "2x+4=10"], ["2x=x", "2x=6"], ["x=3"]],
        "correct, top guesses right": [["2x+4=10"], ["2x=6"], ["x=3"]],
        "NEW: problem unreadable, then student error": [["???", "q?"], ["2x=14"], ["x=7"]],
        "NEW: middle line unreadable, error still caught": [["2x+4=10"], ["???"], ["2x=14"], ["x=7"]],
    }
    for name, guesses in tests.items():
        print(name)
        for text, label in choose_and_label(guesses):
            print(f"   {text:10} {label}")