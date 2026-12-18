"""Step 4: NeuroMem (CM1K-style) reference model.

Replication of Zhou & Abbaszadeh (NSS/MIC 2020), neuromorphic gamma-ray anomaly detection.
This is the golden reference for the RTL: every rule here must be copied exactly
in SystemVerilog, and Phase 8 checks the RTL against it vector by vector.

Rules (checklist Phase 4, "Decided rules"), from IBM's ZISC patent US5621863
(FIG. 15) and the CM1K Hardware User's Manual v4.0.3:

  1. A committed neuron fires when D < AIF (strict).  D = L1 distance.
  2. LEARN with category C != 0. Fire flags come from the AIFs before this step.
     If a firing neuron has category C, nothing is committed. Otherwise the first
     free neuron commits with AIF = min(MaxIF, Dmin), Dmin = smallest distance
     among the FIRING neurons (MaxIF if none fire). If Dmin <= MinIF: AIF = MinIF,
     degenerate flag set.
  3. Every firing neuron with category != C sets AIF = D exactly.
     If D <= MinIF: AIF = MinIF, degenerate flag set (the flag is sticky).
  4. Category 0 never commits; it only shrinks firing neurons.
     Category 0 also marks a free neuron.
  5. Defaults MinIF = 2, MaxIF = 0x4000. Both are fixed for a model's lifetime.
  6. Winner = smallest distance, then lowest category, then lowest neuron ID.
  7. CM1K widths: 16-bit distance and AIF, 15-bit category, degenerate = bit 15.
  8. RBF mode, L1 norm, one context.
  9. With one category only, rules 3 and 4 never trigger: every AIF = MaxIF.

Neuron IDs start at 1 (0 = no neuron), like the CM1K's NID register.
When no neuron fires, recognize() reports nid 0, distance 0xFFFF, category 0.
Anomaly rule (background-only training): anomaly = no neuron fired.

Usage:
    from neuromem import NeuroMem
    nm = NeuroMem(n_neurons=1024, max_if=3000)
    nm.train(train_vectors, cat=1)
    res = nm.recognize_batch(test_vectors)
    anomaly = ~res["fired"]

Tests: model/test_neuromem.py (pytest). Smoke run on real data: model/step4_smoke.py
"""
from collections import namedtuple
from pathlib import Path

import numpy as np

VEC_LEN = 256
DIST_NONE = 0xFFFF       # distance read back when no neuron fires (CM1K end-of-list value)
CAT_MAX = 0x7FFF         # 15-bit category
DEG_BIT = 0x8000         # bit 15 of the category register = degenerate flag
MINIF_DEFAULT = 2
MAXIF_DEFAULT = 0x4000
REG_MAX = 0xFFFF         # 16-bit AIF / MaxIF register

Recognition = namedtuple("Recognition", "fired nid dist cat degenerate n_fired status")
Recognition.__doc__ = """Result of one RECOGNIZE.
fired: any neuron fired. nid: winning neuron (1-based, 0 = none). dist: its distance
(0xFFFF if none). cat: its category (0 if none). degenerate: winner's degenerate flag.
n_fired: number of firing neurons. status: 'unknown' (none fired), 'identified'
(all firing neurons share one category) or 'uncertain' (several categories fired)."""

LearnResult = namedtuple("LearnResult", "committed nid aif degenerate n_fired n_shrunk full")
LearnResult.__doc__ = """Result of one LEARN.
committed: a new neuron was committed. nid: its ID (0 if none). aif: its AIF (0 if none).
degenerate: its degenerate flag. n_fired: neurons that fired before learning.
n_shrunk: wrong-category firing neurons whose AIF was reduced. full: a commit was
needed but every neuron is taken."""


class NeuroMem:
    """A chain of identical neurons, each holding one prototype vector.

    State is kept in fixed-size arrays, as in hardware:
        protos[i]  uint8 prototype            (neuron memory)
        cat[i]     uint16 category, 0 = free  (category register, bits 14:0)
        aif[i]     uint16 active influence field
        deg[i]     bool degenerate flag       (category register, bit 15)
        n          committed neurons; index n is the ready-to-learn neuron (daisy chain)
    Neuron ID = index + 1.
    """

    def __init__(self, n_neurons=1024, vec_len=VEC_LEN, max_if=MAXIF_DEFAULT, min_if=MINIF_DEFAULT):
        n_neurons, vec_len, max_if, min_if = int(n_neurons), int(vec_len), int(max_if), int(min_if)
        if not 1 <= n_neurons <= 0xFFFF:
            raise ValueError("n_neurons must be in 1..65535")
        if vec_len < 1 or vec_len * 255 >= DIST_NONE:
            raise ValueError("vec_len * 255 must stay below 0xFFFF so a distance never equals the no-fire value")
        if not 1 <= min_if <= max_if <= REG_MAX:
            raise ValueError("need 1 <= min_if <= max_if <= 0xFFFF")
        self.n_neurons, self.vec_len = n_neurons, vec_len
        self.max_if, self.min_if = max_if, min_if
        self.reset()

    def reset(self):
        """Forget everything (CM1K FORGET), keeping MaxIF and MinIF."""
        self.protos = np.zeros((self.n_neurons, self.vec_len), np.uint8)
        self.cat = np.zeros(self.n_neurons, np.uint16)
        self.aif = np.zeros(self.n_neurons, np.uint16)
        self.deg = np.zeros(self.n_neurons, bool)
        self.n = 0

    # ---------------------------------------------------------------- helpers
    def _vec(self, v):
        """Check one input vector and return it as uint8."""
        a = np.asarray(v)
        if a.shape != (self.vec_len,):
            raise ValueError(f"vector must have shape ({self.vec_len},), got {a.shape}")
        return self._as_uint8(a)

    def _vecs(self, X):
        a = np.asarray(X)
        if a.ndim != 2 or a.shape[1] != self.vec_len:
            raise ValueError(f"vectors must have shape (n, {self.vec_len}), got {a.shape}")
        return self._as_uint8(a)

    @staticmethod
    def _as_uint8(a):
        if a.dtype == np.uint8:
            return a
        if not np.issubdtype(a.dtype, np.integer):
            raise TypeError("vector components must be integers")
        if a.size and (a.min() < 0 or a.max() > 255):
            raise ValueError("vector components must be in 0..255")
        return a.astype(np.uint8)

    @staticmethod
    def _cat(cat):
        cat = int(cat)
        if not 0 <= cat <= CAT_MAX:
            raise ValueError("category must be in 0..0x7FFF")
        return cat

    def distances(self, v):
        """L1 distance from v to every committed neuron (int32, length n).

        Converted to int32 before subtracting: uint8 arithmetic would wrap (3 - 5 = 254)."""
        v = self._vec(v)
        return np.abs(self.protos[:self.n].astype(np.int32) - v.astype(np.int32)).sum(axis=1)

    @staticmethod
    def _winner(d, cat, fired):
        """Index of the winner among firing neurons: min distance, then category, then index."""
        idx = np.flatnonzero(fired)
        key = (d[idx].astype(np.int64) << 32) | (cat[idx].astype(np.int64) << 16) | idx.astype(np.int64)
        return int(idx[np.argmin(key)])

    # ---------------------------------------------------------------- recognize
    def recognize(self, v):
        """RECOGNIZE one vector. Changes nothing."""
        d = self.distances(v)
        fired = d < self.aif[:self.n]
        n_fired = int(fired.sum())
        if n_fired == 0:
            return Recognition(False, 0, DIST_NONE, 0, False, 0, "unknown")
        c = self.cat[:self.n]
        w = self._winner(d, c, fired)
        status = "identified" if np.unique(c[fired]).size == 1 else "uncertain"
        return Recognition(True, w + 1, int(d[w]), int(c[w]), bool(self.deg[w]), n_fired, status)

    def recognize_batch(self, X, chunk=256):
        """RECOGNIZE many vectors at once. Same answers as recognize(), vector by vector.

        Returns a dict of arrays: fired (bool), nid, dist, cat (int32), degenerate (bool),
        n_fired (int32), uncertain (bool)."""
        X = self._vecs(X)
        m, n = len(X), self.n
        out = {
            "fired": np.zeros(m, bool),
            "nid": np.zeros(m, np.int32),
            "dist": np.full(m, DIST_NONE, np.int32),
            "cat": np.zeros(m, np.int32),
            "degenerate": np.zeros(m, bool),
            "n_fired": np.zeros(m, np.int32),
            "uncertain": np.zeros(m, bool),
        }
        if n == 0 or m == 0:
            return out
        P = self.protos[:n].astype(np.int16)
        aif = self.aif[:n].astype(np.int32)
        c = self.cat[:n].astype(np.int64)
        ids = np.arange(n, dtype=np.int64)
        for s in range(0, m, chunk):
            Xc = X[s:s + chunk].astype(np.int16)
            D = np.abs(Xc[:, None, :] - P[None, :, :]).sum(axis=2, dtype=np.int32)   # (k, n)
            F = D < aif[None, :]
            key = (D.astype(np.int64) << 32) | (c[None, :] << 16) | ids[None, :]
            key[~F] = np.iinfo(np.int64).max
            w = np.argmin(key, axis=1)
            any_f = F.any(axis=1)
            r = np.arange(len(Xc))
            sl = slice(s, s + len(Xc))
            out["fired"][sl] = any_f
            out["n_fired"][sl] = F.sum(axis=1)
            out["nid"][sl] = np.where(any_f, w + 1, 0)
            out["dist"][sl] = np.where(any_f, D[r, w], DIST_NONE)
            out["cat"][sl] = np.where(any_f, c[w], 0)
            out["degenerate"][sl] = any_f & self.deg[:n][w]
            cmin = np.where(F, c[None, :], np.iinfo(np.int64).max).min(axis=1)
            cmax = np.where(F, c[None, :], -1).max(axis=1)
            out["uncertain"][sl] = any_f & (cmin != cmax)
        return out

    # ---------------------------------------------------------------- learn
    def learn(self, v, cat):
        """LEARN one vector with category cat (rules 2-4)."""
        v = self._vec(v)
        cat = self._cat(cat)
        n = self.n
        d = self.distances(v)
        c = self.cat[:n]
        fired = d < self.aif[:n]                 # fire flags from the AIFs before this step
        n_fired = int(fired.sum())
        identified = bool(np.any(fired & (c == cat)))

        # rule 2, worked out before any shrinking: Dmin over firing neurons, clamped to MaxIF
        new_aif = min(self.max_if, int(d[fired].min())) if n_fired else self.max_if

        # rule 3: wrong-category firing neurons shrink to their distance, floored at MinIF
        wrong = fired & (c != cat)
        n_shrunk = int(wrong.sum())
        if n_shrunk:
            dw = d[wrong]
            low = dw <= self.min_if
            self.aif[:n][wrong] = np.where(low, self.min_if, dw).astype(np.uint16)
            self.deg[:n][wrong] |= low

        # rule 4: category 0 never commits; an identified vector is not committed again
        if cat == 0 or identified:
            return LearnResult(False, 0, 0, False, n_fired, n_shrunk, False)
        if n == self.n_neurons:
            return LearnResult(False, 0, 0, False, n_fired, n_shrunk, True)

        degenerate = new_aif <= self.min_if
        aif = self.min_if if degenerate else new_aif
        self.protos[n] = v
        self.cat[n] = cat
        self.aif[n] = aif
        self.deg[n] = degenerate
        self.n = n + 1
        return LearnResult(True, n + 1, aif, degenerate, n_fired, n_shrunk, False)

    def train(self, X, cat=1, skip_repeats=False, progress_every=0):
        """LEARN every row of X, in order, with one category.

        The order matters: the same vectors in another order can commit different neurons.

        skip_repeats=True learns only the first copy of each distinct vector. That gives the
        same result only while the network holds a single category (no AIF ever shrinks, so
        a repeat always fires and never commits). It is refused otherwise.

        Returns a dict: presented, learned (calls to learn), committed, full (commits refused
        because the chain was full), n_committed (total neurons afterwards)."""
        X = self._vecs(X)
        cat = self._cat(cat)
        rows = np.arange(len(X))
        if skip_repeats:
            if cat == 0 or np.any(self.cat[:self.n] != cat):
                raise ValueError("skip_repeats is only exact while the network holds one category")
            _, first = np.unique(X, axis=0, return_index=True)
            rows = np.sort(first)
        committed = full = 0
        for k, i in enumerate(rows, 1):
            r = self.learn(X[i], cat)
            committed += r.committed
            full += r.full
            if progress_every and k % progress_every == 0:
                print(f"  learned {k:,}/{len(rows):,}  neurons {self.n:,}", flush=True)
        return {"presented": len(X), "learned": len(rows), "committed": committed,
                "full": full, "n_committed": self.n}

    # ---------------------------------------------------------------- state
    def category_register(self):
        """Category registers as the CM1K stores them: category | 0x8000 if degenerate."""
        return (self.cat[:self.n] | (self.deg[:self.n].astype(np.uint16) * DEG_BIT)).astype(np.uint16)

    def save(self, path):
        """Save the committed neurons (knowledge) to an .npz file."""
        np.savez(Path(path), protos=self.protos[:self.n], cat=self.cat[:self.n],
                 aif=self.aif[:self.n], deg=self.deg[:self.n],
                 params=np.array([self.n_neurons, self.vec_len, self.max_if, self.min_if]))

    @classmethod
    def load(cls, path):
        z = np.load(Path(path))
        n_neurons, vec_len, max_if, min_if = (int(x) for x in z["params"])
        nm = cls(n_neurons, vec_len, max_if, min_if)
        k = len(z["cat"])
        nm.protos[:k], nm.cat[:k], nm.aif[:k], nm.deg[:k] = z["protos"], z["cat"], z["aif"], z["deg"]
        nm.n = k
        return nm

    def __repr__(self):
        return (f"NeuroMem({self.n}/{self.n_neurons} neurons, vec_len={self.vec_len}, "
                f"max_if={self.max_if}, min_if={self.min_if})")
