"""محرك «الأسطول» لشبكة Diehl & Cook: يشغّل عدة تجارب مستقلة (بذور/أذرع مختلفة) خطوة بخطوة معاً.

نفس معادلات experiments/dc_snn.py بالضبط (نفس الثوابت)، لكن الحالة مصفوفات (تجارب × خلايا) فتكلفة
بايثون لكل خطوة تتوزّع على كل التجارب. كل تجربة لها مولّد عشوائي خاص (النتيجة لا تعتمد على من يشاركها).
الخلايا «غير المولودة» (للنمو) موجودة مسبقاً بعتبة لا نهائية ولا تتعلّم حتى تولد بشهادة ميلاد.
"""
import numpy as np

from experiments.dc_snn import (BASE_RATE, DT, E_INH_E, MIN_SPIKES, NORM_TOTAL, NU_POST, NU_PRE, OFFSET,
                                REFRAC_E, REFRAC_I, T_PRESENT, TAU_E, TAU_GE, TAU_GI, TAU_I, TAU_POST1,
                                TAU_POST2, TAU_PRE, THETA_DECAY, THETA_INIT, THETA_PLUS, V_REST_E, V_REST_I, V_RESET_E,
                                V_RESET_I, V_THRESH_E, V_THRESH_I, W_EI, W_IE, W_MAX)

STEPS = int(T_PRESENT / DT)


def _spike_events(images, rates_scale, rngs, runs):
    """أحداث المدخل لكل تجربة: (خطوة، تجربة، بكسل) مرتّبة بالخطوة ثم التجربة. Bernoulli دقيق لكل خطوة،
    لكن نولّد أرقاماً عشوائية للبكسلات غير الصفرية فقط (البكسل الصفري معدّله صفر)."""
    T, R, I = [], [], []
    for r, img, sc in zip(runs, images, rates_scale):
        nz = np.flatnonzero(img > 0)
        p = img[nz] * (BASE_RATE * sc / 2.0) * (DT / 1000.0)
        tt, cc = np.nonzero(rngs[r].random((STEPS, nz.size)) < p[None, :])
        T.append(tt); R.append(np.full(tt.size, r)); I.append(nz[cc])
    T, R, I = np.concatenate(T), np.concatenate(R), np.concatenate(I)
    order = np.lexsort((R, T))
    T, R, I = T[order], R[order], I[order]
    return np.searchsorted(T, np.arange(STEPS + 1)), R, I


class Fleet:
    def __init__(self, n_runs, n_max, n_alive, seeds, n_in=784, protect_level=0.95, tag_full=0.1):
        self.R, self.N, self.n_in = n_runs, n_max, n_in
        self.seeds = [int(s) for s in seeds]
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.protect_level, self.tag_full = protect_level, tag_full
        self.W = np.zeros((n_runs, n_in, n_max))
        self.C = np.zeros((n_runs, n_in, n_max))
        self.theta = np.full((n_runs, n_max), THETA_INIT)
        self.alive = np.zeros((n_runs, n_max), dtype=bool)
        self.cells = [[] for _ in range(n_runs)]
        self.images_seen = np.zeros(n_runs, dtype=int)
        self.nights = np.zeros(n_runs, dtype=int)
        self.sleep_log = [[] for _ in range(n_runs)]
        self.growth_log = [[] for _ in range(n_runs)]
        for r in range(n_runs):
            self.birth(r, n_alive[r], origin="initial", lesson=None, reason="البنية الأولية")
        self.W_ref = self.W.copy()

    # ---------- البنية والنمو ----------
    def birth(self, r, k, origin, lesson, reason):
        free = np.flatnonzero(~self.alive[r])[:k]
        if free.size < k:
            raise RuntimeError("سعة الأسطول لا تكفي للنمو")
        w = (self.rngs[r].random((self.n_in, k)) + 0.01) * 0.3
        w *= NORM_TOTAL / w.sum(axis=0, keepdims=True)
        self.W[r][:, free] = w
        self.C[r][:, free] = 0.0
        if hasattr(self, "W_ref"):
            self.W_ref[r][:, free] = w
        self.theta[r, free] = THETA_INIT
        self.alive[r, free] = True
        for j in free:
            self.cells[r].append({"id": int(j), "origin": origin, "lesson": lesson,
                                  "born_image": int(self.images_seen[r]), "reason": reason})
        return free

    def committed_share(self, r):
        a = self.alive[r]
        return float(((self.W[r][:, a] * self.C[r][:, a]).sum(axis=0) / NORM_TOTAL).mean())

    def maybe_grow(self, r, lesson, max_committed, n_new):
        share = self.committed_share(r)
        if share <= max_committed:
            return np.array([], dtype=int)
        new = self.birth(r, n_new, origin="growth", lesson=lesson,
                         reason=f"السعة: {share:.0%} من الوزن محمي بذكريات سابقة (الحد {max_committed:.0%})")
        self.growth_log[r].append({"image": int(self.images_seen[r]), "lesson": lesson,
                                   "committed_share": round(share, 4), "cells": new.tolist()})
        return new

    # ---------- النوم (K-NABD، all_tagged) ----------
    def tag_load(self, r):
        a = self.alive[r]
        return np.maximum(self.W[r][:, a] - self.W_ref[r][:, a], 0.0).sum(axis=0) / NORM_TOTAL

    def sleep(self, r, lesson=None):
        before = (self.W[r] * self.C[r]).sum(axis=0)
        tags = np.maximum(self.W[r] - self.W_ref[r], 0.0)
        new_c = self.protect_level * np.minimum(1.0, tags / self.tag_full)
        new_c[:, ~self.alive[r]] = 0.0
        self.C[r] = np.maximum(self.C[r], new_c)
        gained = (self.W[r] * self.C[r]).sum(axis=0) - before
        self.W_ref[r] = self.W[r].copy()
        self.nights[r] += 1
        self.sleep_log[r].append({"night": int(self.nights[r]), "image": int(self.images_seen[r]),
                                  "lesson": lesson, "protected_synapses": int((new_c > 0).sum()),
                                  "gained_protected_mass": gained.round(4).tolist()})

    # ---------- التطبيع ----------
    def normalize(self, runs):
        W, C = self.W[runs], self.C[runs]
        protected = (W * C).sum(axis=1)
        free_w = W * (1.0 - C)
        free = free_w.sum(axis=1)
        scale = np.where(free > 0, np.maximum(NORM_TOTAL - protected, 0.0) / np.maximum(free, 1e-12), 1.0)
        self.W[runs] = np.clip(W * C + free_w * scale[:, None, :], 0.0, W_MAX)

    # ---------- التعلّم: جولة عرض لعدة تجارب معاً ----------
    def train_round(self, runs, images, intensity):
        """كل تجربة في runs تعرض صورتها (تعلّم). يرجع عدد نبضات كل تجربة (للإعادة بشدة أعلى إذا < 5)."""
        runs = np.asarray(runs)
        Rk, N = runs.size, self.N
        bounds, er, ei = _spike_events(images, intensity, self.rngs, runs)
        slot = np.empty(self.R, dtype=int); slot[runs] = np.arange(Rk)
        er = slot[er]                                           # فهرس محلي داخل الجولة
        whole = Rk == self.R and np.array_equal(runs, np.arange(self.R))
        W, C, theta = (self.W, self.C, self.theta) if whole else (self.W[runs], self.C[runs], self.theta[runs])
        plastic = 1.0 - C
        thresh = np.where(self.alive[runs], theta - OFFSET + V_THRESH_E, np.inf)
        v_e = np.full((Rk, N), V_REST_E); ge_e = np.zeros((Rk, N)); gi_e = np.zeros((Rk, N))
        ref_e = np.full((Rk, N), -1)
        v_i = np.full((Rk, N), V_REST_I); ge_i = np.zeros((Rk, N)); ref_i = np.full((Rk, N), -1)
        t_pre = np.full((Rk, self.n_in), -1e9); t_post = np.full((Rk, N), -1e9)
        counts = np.zeros((Rk, N))
        k1, k2, kpre = DT / TAU_POST1, DT / TAU_POST2, DT / TAU_PRE
        de_ge, de_gi, ke, ki = np.exp(-DT / TAU_GE), np.exp(-DT / TAU_GI), DT / TAU_E, DT / TAU_I
        r_e, r_i = int(REFRAC_E / DT), int(REFRAC_I / DT)
        any_post = False
        for t in range(STEPS):
            a, b = bounds[t], bounds[t + 1]
            if b > a:
                rr, ii = er[a:b], ei[a:b]
                rows = W[rr, ii]                                 # (K, N)
                starts = np.flatnonzero(np.r_[True, rr[1:] != rr[:-1]])
                ge_e[rr[starts]] += np.add.reduceat(rows, starts, axis=0)
                t_pre[rr, ii] = t
                if any_post:
                    post1 = np.exp((t_post[rr] - t) * k1)
                    W[rr, ii] = np.maximum(rows - NU_PRE * post1 * plastic[rr, ii], 0.0)
            act = ref_e < t
            g = 1.0 + ge_e + gi_e                               # أويلر الأسّية (انظر dc_numba)
            v_inf = (V_REST_E + gi_e * E_INH_E) / g
            v_e = np.where(act, v_inf + (v_e - v_inf) * np.exp(-g * ke), v_e)
            ge_e *= de_ge; gi_e *= de_gi
            fired = (v_e > thresh) & act
            if fired.any():
                fr, fj = np.nonzero(fired)
                v_e[fr, fj] = V_RESET_E
                ref_e[fr, fj] = t + r_e
                counts[fr, fj] += 1
                ge_i[fr, fj] += W_EI
                theta[fr, fj] += THETA_PLUS
                thresh[fr, fj] += THETA_PLUS
                pre = np.exp((t_pre[fr] - t) * kpre)              # (Kf, n_in)
                post2 = np.exp((t_post[fr, fj] - t) * k2)         # قبل هذي النبضة
                cols = W[fr, :, fj]                               # (Kf, n_in)
                W[fr, :, fj] = np.minimum(cols + NU_POST * pre * post2[:, None] * plastic[fr, :, fj], W_MAX)
                t_post[fr, fj] = t
                any_post = True
            act_i = ref_i < t
            gI = 1.0 + ge_i
            v_i = np.where(act_i, V_REST_I / gI + (v_i - V_REST_I / gI) * np.exp(-gI * ki), v_i)
            ge_i *= de_ge
            fired_i = (v_i > V_THRESH_I) & act_i
            if fired_i.any():
                v_i[fired_i] = V_RESET_I
                ref_i[fired_i] = t + r_i
                gi_e += W_IE * (fired_i.sum(axis=1, keepdims=True) - fired_i)
        if not whole:
            self.W[runs], self.theta[runs] = W, theta
        return counts

    def present(self, runs, images):
        """عرض صورة لكل تجربة مع قاعدة D&C: أقل من 5 نبضات ← نزيد الشدة ونعيد (للتجارب المعنية فقط)."""
        runs = np.asarray(runs)
        intensity = np.full(runs.size, 2.0)
        pending = np.arange(runs.size)
        while pending.size:
            c = self.train_round(runs[pending], images[pending], intensity[pending])
            self.theta[runs[pending]] *= THETA_DECAY       # تلاشي θ خلال العرض + الراحة (كود D&C)
            ok = c.sum(axis=1) >= MIN_SPIKES
            intensity[pending[~ok]] += 1.0
            pending = pending[~ok & (intensity[pending] <= 32)]
        self.normalize(runs)
        self.images_seen[runs] += 1

    # ---------- القراءة: استجابات بلا تعلّم لشبكة تجربة واحدة ----------
    def respond(self, r, images, key=0, batch=128, silenced=None):
        """استجابات (صور × خلايا حيّة). العشوائية من (بذرة التجربة، key) فقط ← لا تعتمد على تجميع الأسطول،
        ونفس key = نفس نبضات المدخل (مقارنة مزدوجة دقيقة بين شبكة كاملة وشبكة مُبطَل بعض خلاياها)."""
        out = np.zeros((len(images), self.N))
        todo, intensity = np.arange(len(images)), 2.0
        rng = np.random.default_rng([self.seeds[r], 424242, key])
        while todo.size and intensity <= 32:
            for s in range(0, todo.size, batch):
                ids = todo[s:s + batch]
                out[ids] = self._respond_batch(r, images[ids], intensity, rng, silenced)
            todo = todo[out[todo].sum(axis=1) < MIN_SPIKES]
            intensity += 1.0
        return out[:, self.alive[r]]

    def _respond_batch(self, r, imgs, intensity, rng, silenced):
        B, N = len(imgs), self.N
        bounds, eb, ei = self._events_shared_rng(imgs, intensity, rng)
        W = self.W[r]
        th = np.where(self.alive[r], self.theta[r] - OFFSET + V_THRESH_E, np.inf)
        if silenced is not None:
            th = np.where(silenced, np.inf, th)
        thresh = np.broadcast_to(th, (B, N))
        v_e = np.full((B, N), V_REST_E); ge_e = np.zeros((B, N)); gi_e = np.zeros((B, N))
        ref_e = np.full((B, N), -1)
        v_i = np.full((B, N), V_REST_I); ge_i = np.zeros((B, N)); ref_i = np.full((B, N), -1)
        counts = np.zeros((B, N))
        de_ge, de_gi, ke, ki = np.exp(-DT / TAU_GE), np.exp(-DT / TAU_GI), DT / TAU_E, DT / TAU_I
        r_e, r_i = int(REFRAC_E / DT), int(REFRAC_I / DT)
        for t in range(STEPS):
            a, b = bounds[t], bounds[t + 1]
            if b > a:
                bb, ii = eb[a:b], ei[a:b]
                starts = np.flatnonzero(np.r_[True, bb[1:] != bb[:-1]])
                ge_e[bb[starts]] += np.add.reduceat(W[ii], starts, axis=0)
            act = ref_e < t
            g = 1.0 + ge_e + gi_e                               # أويلر الأسّية (انظر dc_numba)
            v_inf = (V_REST_E + gi_e * E_INH_E) / g
            v_e = np.where(act, v_inf + (v_e - v_inf) * np.exp(-g * ke), v_e)
            ge_e *= de_ge; gi_e *= de_gi
            fired = (v_e > thresh) & act
            if fired.any():
                v_e[fired] = V_RESET_E
                ref_e[fired] = t + r_e
                counts += fired
                ge_i += fired * W_EI
            act_i = ref_i < t
            gI = 1.0 + ge_i
            v_i = np.where(act_i, V_REST_I / gI + (v_i - V_REST_I / gI) * np.exp(-gI * ki), v_i)
            ge_i *= de_ge
            fired_i = (v_i > V_THRESH_I) & act_i
            if fired_i.any():
                v_i[fired_i] = V_RESET_I
                ref_i[fired_i] = t + r_i
                gi_e += W_IE * (fired_i.sum(axis=1, keepdims=True) - fired_i)
        return counts

    @staticmethod
    def _events_shared_rng(imgs, intensity, rng):
        T, Bv, I = [], [], []
        for k, img in enumerate(imgs):
            nz = np.flatnonzero(img > 0)
            p = img[nz] * (BASE_RATE * intensity / 2.0) * (DT / 1000.0)
            tt, cc = np.nonzero(rng.random((STEPS, nz.size)) < p[None, :])
            T.append(tt); Bv.append(np.full(tt.size, k)); I.append(nz[cc])
        T, Bv, I = np.concatenate(T), np.concatenate(Bv), np.concatenate(I)
        o = np.lexsort((Bv, T))
        T, Bv, I = T[o], Bv[o], I[o]
        return np.searchsorted(T, np.arange(STEPS + 1)), Bv, I
