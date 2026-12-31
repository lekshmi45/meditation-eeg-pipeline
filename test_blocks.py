from blocks import find_blocks

M = [(0, "Eyes Open"), (90, "Eyes Closed"), (180, "Meditation Start"),
     (1200, "Meditation End"), (1290, "Eyes Closed"), (1380, "Eyes Open")]


def test_normal():
    s = {t: (a, b) for t, a, b in find_blocks(M, 1500)[0]}
    assert s["EO_base"] == (5, 85) and s["EC_base"] == (95, 175)
    assert s["Med_P1"] == (185, 1080) and "Med_P2" not in s
    assert s["Post_EC"] == (1295, 1375) and s["Post_EO"] == (1385, 1495)


def test_missing_end_is_inferred():
    rep = find_blocks([m for m in M if m[1] != "Meditation End"], 1500)[1]
    assert next(r for r in rep if r["Block"] == "Meditation")["End_inferred"]


def test_no_markers():
    assert find_blocks([], 1500)[0] == []
