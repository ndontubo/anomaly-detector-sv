"""Unit tests for the NeuroMem reference model (checklist Phase 4).

Run from the repo root:
    python -m pytest model/test_neuromem.py -v

Most tests use 4-byte vectors so every distance can be checked by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuromem import DIST_NONE, NeuroMem  # noqa: E402


def nm4(**kw):
    """A small network with 4-byte vectors."""
    kw.setdefault("n_neurons", 8)
    return NeuroMem(vec_len=4, **kw)


Z = [0, 0, 0, 0]


# ---------------------------------------------------------------- distance
def test_distance_does_not_wrap():
    nm = nm4()
    nm.learn([5, 0, 0, 0], 1)
    assert nm.distances(np.array([3, 0, 0, 0], np.uint8))[0] == 2      # not 254


def test_distance_is_l1():
    nm = nm4()
    nm.learn([10, 20, 30, 40], 1)
    assert nm.distances([13, 15, 30, 50])[0] == 3 + 5 + 0 + 10


def test_max_distance_256_bytes():
    nm = NeuroMem(n_neurons=2)
    nm.learn(np.zeros(256, np.uint8), 1)
    d = nm.distances(np.full(256, 255, np.uint8))[0]
    assert d == 65280 and d < DIST_NONE


# ---------------------------------------------------------------- recognize
def test_empty_chain():
    r = nm4().recognize(Z)
    assert (r.fired, r.nid, r.dist, r.cat, r.n_fired, r.status) == (False, 0, DIST_NONE, 0, 0, "unknown")


def test_fire_is_strict_less_than():
    nm = nm4(max_if=10)
    nm.learn(Z, 1)
    assert not nm.recognize([10, 0, 0, 0]).fired          # D = AIF: no fire
    r = nm.recognize([9, 0, 0, 0])                        # D = AIF - 1: fires
    assert (r.fired, r.nid, r.dist, r.cat, r.status) == (True, 1, 9, 1, "identified")


# ---------------------------------------------------------------- learn, one category
def test_first_learn_commits_with_maxif():
    nm = nm4(max_if=100)
    r = nm.learn([1, 2, 3, 4], 1)
    assert (r.committed, r.nid, r.aif, r.degenerate) == (True, 1, 100, False)
    assert nm.n == 1 and nm.cat[0] == 1 and list(nm.protos[0]) == [1, 2, 3, 4]


def test_repeat_does_not_commit():
    nm = nm4(max_if=100)
    nm.learn([1, 2, 3, 4], 1)
    r = nm.learn([1, 2, 3, 4], 1)
    assert not r.committed and nm.n == 1


def test_one_category_commits_only_outside_maxif():
    nm = nm4(max_if=10)
    nm.learn(Z, 1)
    assert not nm.learn([9, 0, 0, 0], 1).committed       # inside the field
    r = nm.learn([10, 0, 0, 0], 1)                        # on the edge: outside
    assert r.committed and r.aif == 10 and r.n_fired == 0
    assert list(nm.aif[:nm.n]) == [10, 10]                # one category: nothing shrinks


# ---------------------------------------------------------------- learn, two categories
def test_wrong_category_shrinks_to_distance_and_new_neuron_gets_dmin():
    nm = nm4(max_if=100)
    nm.learn(Z, 1)
    r = nm.learn([30, 0, 0, 0], 2)                        # neuron 1 fires at D = 30
    assert r.n_fired == 1 and r.n_shrunk == 1
    assert nm.aif[0] == 30                                # AIF = D exactly, not D - 1
    assert (r.committed, r.nid, r.aif) == (True, 2, 30)   # min(MaxIF, Dmin) = 30
    s = nm.recognize([30, 0, 0, 0])
    assert (s.nid, s.dist, s.n_fired) == (2, 0, 1)        # neuron 1 no longer fires (30 < 30 is false)


def test_dmin_counts_only_firing_neurons():
    nm = nm4(max_if=100)
    nm.learn(Z, 1)
    nm.learn([10, 0, 0, 0], 0)                            # category 0 shrinks neuron 1 to AIF 10
    assert nm.aif[0] == 10 and nm.n == 1
    r = nm.learn([40, 0, 0, 0], 2)                        # neuron 1 at D = 40 does not fire
    assert r.n_fired == 0 and r.aif == 100                # MaxIF, not 40


def test_right_category_firing_blocks_commit_but_wrong_still_shrinks():
    nm = nm4(max_if=100)
    nm.learn(Z, 1)                                        # n1 cat 1
    nm.learn([50, 0, 0, 0], 2)                            # n1 fires (50 < 100), shrinks to 50; n2 cat 2 gets AIF 50
    assert list(nm.aif[:2]) == [50, 50]
    r = nm.learn([20, 0, 0, 0], 1)                        # n1 (cat 1) fires at 20, n2 (cat 2) fires at 30
    assert not r.committed and r.n_fired == 2 and r.n_shrunk == 1
    assert list(nm.aif[:2]) == [50, 30]


def test_shrink_floor_and_degenerate_flag():
    nm = nm4(max_if=100, min_if=5)
    nm.learn(Z, 1)
    r = nm.learn([3, 0, 0, 0], 2)                         # D = 3 < MinIF
    assert nm.aif[0] == 5 and nm.deg[0]
    assert (r.aif, r.degenerate) == (5, True)             # new neuron: Dmin = 3 <= MinIF
    assert list(nm.category_register()) == [0x8001, 0x8002]


def test_degenerate_when_distance_equals_minif():
    nm = nm4(max_if=100, min_if=5)
    nm.learn(Z, 1)
    r = nm.learn([5, 0, 0, 0], 2)                         # D = MinIF counts (D <= MinIF)
    assert nm.aif[0] == 5 and nm.deg[0] and r.degenerate


def test_degenerate_flag_is_sticky():
    nm = nm4(max_if=100, min_if=5)
    nm.learn(Z, 1)
    nm.learn([3, 0, 0, 0], 2)
    assert nm.deg[0]
    nm.learn([0, 2, 0, 0], 1)                             # more learning does not clear it
    assert nm.deg[0]


def test_category_zero_never_commits_only_shrinks():
    nm = nm4(max_if=100)
    nm.learn(Z, 1)
    r = nm.learn([7, 0, 0, 0], 0)
    assert not r.committed and nm.n == 1 and nm.aif[0] == 7
    assert not nm.learn([90, 90, 90, 90], 0).committed    # nothing fires: still no commit


# ---------------------------------------------------------------- ties
def test_tie_lower_category_wins_over_lower_id():
    nm = nm4(max_if=100)
    nm.learn([10, 0, 0, 0], 2)                            # n1 cat 2
    nm.learn([0, 10, 0, 0], 1)                            # n1 fires at 20 -> AIF 20; n2 cat 1 AIF 20
    r = nm.recognize([5, 5, 0, 0])                        # both at D = 10
    assert (r.nid, r.cat, r.dist, r.n_fired, r.status) == (2, 1, 10, 2, "uncertain")


def test_tie_same_category_lowest_id_wins():
    nm = nm4(max_if=15)
    nm.learn([10, 0, 0, 0], 1)
    nm.learn([0, 10, 0, 0], 1)                            # D = 20 >= 15: commits n2
    r = nm.recognize([5, 5, 0, 0])
    assert (r.nid, r.dist, r.n_fired, r.status) == (1, 10, 2, "identified")


def test_closest_wins_regardless_of_id():
    nm = nm4(max_if=50)
    nm.learn(Z, 1)
    nm.learn([60, 0, 0, 0], 1)
    assert nm.recognize([40, 0, 0, 0]).nid == 2           # D = 40 vs 20


# ---------------------------------------------------------------- full chain
def test_full_chain_refuses_commit_but_still_shrinks():
    nm = nm4(n_neurons=1, max_if=100)
    nm.learn(Z, 1)
    r = nm.learn([30, 0, 0, 0], 2)
    assert (r.committed, r.full, r.n_shrunk) == (False, True, 1)
    assert nm.n == 1 and nm.aif[0] == 30


# ---------------------------------------------------------------- inputs
def test_rejects_bad_inputs():
    nm = nm4()
    with pytest.raises(ValueError):
        nm.learn([0, 0, 0], 1)                            # wrong length
    with pytest.raises(ValueError):
        nm.learn([0, 0, 0, 256], 1)                       # not a byte
    with pytest.raises(ValueError):
        nm.learn(Z, 0x8000)                               # category is 15 bits
    with pytest.raises(TypeError):
        nm.learn([0.5, 0, 0, 0], 1)
    with pytest.raises(ValueError):
        NeuroMem(vec_len=258)                             # 258 * 255 > 0xFFFF
    with pytest.raises(ValueError):
        NeuroMem(max_if=2, min_if=3)


# ---------------------------------------------------------------- batch and fast paths
def random_network(seed, n_vec=300, vec_len=16, cats=(1, 2, 3), max_if=600):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 64, (n_vec, vec_len)).astype(np.uint8)
    nm = NeuroMem(n_neurons=64, vec_len=vec_len, max_if=max_if, min_if=4)
    for x in X[:200]:
        nm.learn(x, int(rng.choice(cats)))
    return nm, X


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_batch_matches_single(seed):
    nm, X = random_network(seed)
    assert nm.n > 1
    b = nm.recognize_batch(X, chunk=37)
    for i, x in enumerate(X):
        r = nm.recognize(x)
        assert (b["fired"][i], b["nid"][i], b["dist"][i], b["cat"][i], b["degenerate"][i], b["n_fired"][i]) == \
               (r.fired, r.nid, r.dist, r.cat, r.degenerate, r.n_fired)
        assert b["uncertain"][i] == (r.status == "uncertain")


def test_skip_repeats_gives_identical_state():
    rng = np.random.default_rng(5)
    base = rng.integers(0, 40, (120, 16)).astype(np.uint8)
    X = base[rng.integers(0, len(base), 600)]             # many repeats, mixed order
    a = NeuroMem(n_neurons=200, vec_len=16, max_if=150)
    b = NeuroMem(n_neurons=200, vec_len=16, max_if=150)
    sa = a.train(X, cat=1)
    sb = b.train(X, cat=1, skip_repeats=True)
    assert sb["learned"] < sa["learned"]
    assert a.n == b.n and sa["committed"] == sb["committed"]
    for f in ("protos", "cat", "aif", "deg"):
        assert np.array_equal(getattr(a, f), getattr(b, f))


def test_skip_repeats_refused_with_two_categories():
    nm = nm4()
    nm.learn(Z, 2)
    with pytest.raises(ValueError):
        nm.train(np.zeros((3, 4), np.uint8), cat=1, skip_repeats=True)


def test_order_matters():
    X = np.array([[0, 0, 0, 0], [6, 0, 0, 0], [12, 0, 0, 0]], np.uint8)
    a, b = nm4(max_if=10), nm4(max_if=10)
    a.train(X)                                            # 0, 6 (inside), 12 (outside) -> 2 neurons
    b.train(X[[1, 0, 2]])                                 # 6, 0 (inside), 12 (inside) -> 1 neuron
    assert (a.n, b.n) == (2, 1)


def test_save_load_roundtrip(tmp_path):
    nm, X = random_network(3)
    p = tmp_path / "k.npz"
    nm.save(p)
    nm2 = NeuroMem.load(p)
    assert repr(nm2) == repr(nm)
    b1, b2 = nm.recognize_batch(X), nm2.recognize_batch(X)
    assert all(np.array_equal(b1[k], b2[k]) for k in b1)
