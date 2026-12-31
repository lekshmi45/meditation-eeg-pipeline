"""Marker-based condition blocks (paper Section 2.7). Pure Python.
CHECK the patterns and the selection rule against your own recordings."""
import re

MARKERS = {
    "EO": r"eyes?\s*open",
    "EC": r"eyes?\s*clos",
    "MED_START": r"medit.*(start|begin)|(start|begin).*medit",
    "MED_END": r"medit.*(end|stop)|(end|stop).*medit",
}
# These do NOT end a block; they are only counted inside it.
ARTIFACT = r"artifact|artefact|impedance|movement|cough|swallow|blink|photic|device"
TRIM_S, MIN_BLOCK_S, WINDOW_S, MIN_COVER = 5.0, 60.0, 900.0, 0.80
CONDITIONS = ("EO_base", "EC_base", "Meditation", "Post_EC", "Post_EO")


def kind_of(text):
    t = text.lower()
    if re.search(ARTIFACT, t):
        return "ARTIFACT"
    for k in ("MED_END", "MED_START", "EO", "EC"):
        if re.search(MARKERS[k], t):
            return k
    return "OTHER"


def find_blocks(markers, total_s):
    """markers = [(onset_s, text)]. Returns (segments, report).
    Rule for repeats (CONFIRM THIS): baseline = last stretch before meditation
    starts; post = first stretch after meditation ends."""
    ev = sorted((float(t), kind_of(x), x) for t, x in markers)
    main = [e for e in ev if e[1] != "ARTIFACT"]

    def next_onset(t):
        return next((e[0] for e in main if e[0] > t), total_s)

    found = {}
    start = next((e[0] for e in main if e[1] == "MED_START"), None)
    end, inferred = None, False
    if start is not None:
        end = next((e[0] for e in main if e[1] == "MED_END" and e[0] > start), None)
        if end is None:
            end, inferred = next_onset(start), True
        found["Meditation"] = (start, end, inferred)
        for name, kind in (("EO_base", "EO"), ("EC_base", "EC")):
            c = [e[0] for e in main if e[1] == kind and e[0] < start]
            if c:
                found[name] = (c[-1], next_onset(c[-1]), False)
        for name, kind in (("Post_EC", "EC"), ("Post_EO", "EO")):
            c = [e[0] for e in main if e[1] == kind and e[0] >= end]
            if c:
                found[name] = (c[0], next_onset(c[0]), False)

    segments, report = [], []

    def add(tag, a, b, why="", inferred=False, clipped=False):
        n_art = sum(1 for e in ev if e[1] == "ARTIFACT" and a is not None and a <= e[0] < b)
        report.append(dict(Block=tag, Analysed=not why, Start_s=a, End_s=b,
                           Duration_s=None if a is None else b - a, Reason=why,
                           End_inferred=inferred, Clipped=clipped,
                           Artifact_markers=n_art))
        if not why:
            segments.append((tag, a, b))

    for name in CONDITIONS:
        if name not in found:
            add(name, None, None, "missing marker")
            continue
        a, b, inf = found[name]
        if b - a < MIN_BLOCK_S:
            add(name, a, b, "block shorter than 60 s", inf)
        else:
            add(name, a + TRIM_S, b - TRIM_S, inferred=inf)

    ok = "Meditation" in found and found["Meditation"][1] - start >= MIN_BLOCK_S
    for i in range(3):
        tag, a, b = f"Med_P{i + 1}", i * WINDOW_S, (i + 1) * WINDOW_S
        length = end - start if ok else 0
        cover = max(0.0, min(b, length) - a) / WINDOW_S
        if cover < MIN_COVER:
            add(tag, None, None, "meditation block missing or too short")
        else:
            add(tag, max(start + a, start + TRIM_S), min(start + b, end - TRIM_S),
                inferred=inferred, clipped=length < b)
    unmatched = sorted({e[2] for e in ev if e[1] == "OTHER"})
    return segments, report, unmatched
