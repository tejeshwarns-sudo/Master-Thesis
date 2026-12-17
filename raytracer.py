"""
Deterministic 2.5-D ray tracer used to generate the large-scale multipath data
(path response vectors, PRVs) that the paper obtains from MATLAB's SBR ray tracer.

Propagation mechanisms (each path = one entry of a PRV, eq. (4), (8), (9)):
  * LoS
  * ground (specular) reflection
  * 1st- and 2nd-order specular reflections on vertical building walls (image method)
  * single diffraction around vertical building edges (knife-edge, ITU-R P.526 J(v)),
    only in the LoS-shadow region
Diffuse scattering is ignored, as in the paper.  Every path carries its complex gain,
length, departure direction at the transmitter and arrival direction at the receiver,
so IRS half-space (orientation) filtering can be done afterwards for any theta.

All walls are vertical; a segment is blocked by a wall if it crosses the wall's
footprint below the building height (complete test for closed prisms, see scene.py).
"""
from __future__ import annotations
import numpy as np

KIND = {"los": 0, "ground": 1, "refl1": 2, "refl2": 3, "diff": 4}
_EPS_T = 1e-7


def fresnel(cos_i, eps_r):
    """Unpolarised Fresnel reflection: complex coefficient with |G|^2 = (|TE|^2+|TM|^2)/2."""
    cos_i = np.clip(np.abs(cos_i), 1e-6, 1.0)
    sin2 = 1 - cos_i ** 2
    root = np.sqrt(eps_r - sin2)
    te = (cos_i - root) / (cos_i + root)
    tm = (eps_r * cos_i - root) / (eps_r * cos_i + root)
    mag = np.sqrt((np.abs(te) ** 2 + np.abs(tm) ** 2) / 2)
    return mag * np.exp(1j * np.angle(te))


def knife_edge_loss_db(v):
    v = np.asarray(v, float)
    out = 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)
    return np.where(v > -0.78, out, 0.0)


class RayTracer:
    def __init__(self, scene, cfg, min_path_gain_db: float = -150.0):
        self.s = scene
        self.cfg = cfg
        self.lam = cfg.wavelength
        self.min_gain = 10 ** (min_path_gain_db / 10)
        self.P0, self.P1 = scene.w_p0, scene.w_p1
        self.S = self.P1 - self.P0
        self.N = scene.w_n
        self.H = scene.w_h

    # ------------------------------------------------------------ blockage
    def blocked(self, A, B, chunk=4_000_000):
        """A,B: (S,3) segment end points -> bool (S,)."""
        A = np.atleast_2d(A); B = np.atleast_2d(B)
        nS, nW = len(A), len(self.P0)
        out = np.zeros(nS, bool)
        if nS == 0 or nW == 0:
            return out
        step = max(1, chunk // nW)
        q, s, H = self.P0, self.S, self.H
        for i in range(0, nS, step):
            a, b = A[i:i + step], B[i:i + step]
            r = (b - a)[:, None, :2]                       # (s,1,2)
            qa = q[None] - a[:, None, :2]                  # (s,W,2)
            den = r[..., 0] * s[None, :, 1] - r[..., 1] * s[None, :, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (qa[..., 0] * s[None, :, 1] - qa[..., 1] * s[None, :, 0]) / den
                u = (qa[..., 0] * r[..., 1] - qa[..., 1] * r[..., 0]) / den
            hit = (np.abs(den) > 1e-12) & (t > _EPS_T) & (t < 1 - _EPS_T) & (u >= 0) & (u <= 1)
            z = a[:, None, 2] + t * (b[:, None, 2] - a[:, None, 2])
            out[i:i + step] = np.any(hit & (z < H[None]), axis=1)
        return out

    # ------------------------------------------------------------ helpers
    def _amp(self, L, coef=1.0):
        return coef * self.lam / (4 * np.pi * L) * np.exp(-2j * np.pi * L / self.lam)

    @staticmethod
    def _unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    # ------------------------------------------------------------ main
    def trace(self, tx, rx):
        """tx: (3,), rx: (R,3). Returns dict of flat arrays over all found paths:
        rx (index), amp (complex), length, dep (unit, at Tx, along propagation),
        arr (unit, at Rx, pointing back towards where the wave comes from), kind."""
        tx = np.asarray(tx, float)
        rx = np.atleast_2d(np.asarray(rx, float))
        R = len(rx)
        out = {k: [] for k in ("rx", "amp", "length", "dep", "arr", "kind")}

        def add(idx, amp, L, dep, arr, kind):
            keep = np.abs(amp) ** 2 >= self.min_gain
            if not np.any(keep):
                return
            out["rx"].append(idx[keep]); out["amp"].append(amp[keep]); out["length"].append(L[keep])
            out["dep"].append(dep[keep]); out["arr"].append(arr[keep])
            out["kind"].append(np.full(keep.sum(), KIND[kind]))

        # ---- LoS
        txr = np.repeat(tx[None], R, 0)
        los_blocked = self.blocked(txr, rx)
        idx = np.where(~los_blocked)[0]
        v = rx[idx] - tx
        L = np.linalg.norm(v, axis=1)
        add(idx, self._amp(L), L, self._unit(v), self._unit(-v), "los")

        # ---- ground reflection
        if self.cfg.use_ground_reflection:
            zt, zr = tx[2], rx[:, 2]
            t = zt / (zt + zr)
            G = tx + t[:, None] * (rx - tx); G[:, 2] = 0.0
            ok = ~(self.blocked(txr, G) | self.blocked(G, rx))
            idx = np.where(ok)[0]
            img = tx.copy(); img[2] = -zt
            L = np.linalg.norm(rx[idx] - img, axis=1)
            cos_i = (zt + zr[idx]) / L
            amp = self._amp(L, fresnel(cos_i, self.cfg.ground_eps_r))
            add(idx, amp, L, self._unit(G[idx] - tx), self._unit(G[idx] - rx[idx]), "ground")

        # ---- wall reflections
        if self.cfg.max_wall_reflections >= 1:
            self._refl1(tx, rx, add)
        if self.cfg.max_wall_reflections >= 2:
            self._refl2(tx, rx, add)

        # ---- edge diffraction (LoS-shadowed receivers only)
        if self.cfg.use_edge_diffraction and len(self.s.corners):
            self._diffraction(tx, rx, np.where(los_blocked)[0], add)

        if not out["rx"]:
            return {"rx": np.zeros(0, int), "amp": np.zeros(0, complex), "length": np.zeros(0),
                    "dep": np.zeros((0, 3)), "arr": np.zeros((0, 3)), "kind": np.zeros(0, int)}
        return {k: np.concatenate(v) for k, v in out.items()}

    # ------------------------------------------------------------ 1st order
    def _refl1(self, tx, rx, add):
        P0, S, N, H = self.P0, self.S, self.N, self.H
        st =np.einsum("wk,wk->w", tx[:2] - P0, N)
        walls = np.where(st > 1e-6)[0]
        if len(walls) == 0:
            return
        P0w, Sw, Nw, Hw = P0[walls], S[walls], N[walls], H[walls]
        I = tx[None, :2] - 2 * st[walls, None] * Nw                   # images (W,2)
        rx2 = rx[:, :2]
        sr = np.einsum("rwk,wk->rw", rx2[:, None] - P0w[None], Nw)    # (R,W)
        dv = rx2[:, None] - I[None]                                   # (R,W,2)
        den = np.einsum("rwk,wk->rw", dv, Nw)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.einsum("wk,wk->w", P0w - I, Nw)[None] / den
        Q = I[None] + t[..., None] * dv
        u = np.einsum("rwk,wk->rw", Q - P0w[None], Sw) / np.einsum("wk,wk->w", Sw, Sw)[None]
        D = np.linalg.norm(dv, axis=-1)
        zq = tx[2] + t * (rx[:, None, 2] - tx[2])
        ok = (sr > 1e-6) & (t > 0) & (t < 1) & (u > 0) & (u < 1) & (zq < Hw[None]) & (zq > 0)
        ri, wi = np.where(ok)
        if len(ri) == 0:
            return
        Q3 = np.concatenate([Q[ri, wi], zq[ri, wi, None]], 1)
        L = np.sqrt(D[ri, wi] ** 2 + (rx[ri, 2] - tx[2]) ** 2)
        good = ~(self.blocked(np.repeat(tx[None], len(ri), 0), Q3) | self.blocked(Q3, rx[ri]))
        ri, wi, Q3, L = ri[good], wi[good], Q3[good], L[good]
        dep = self._unit(Q3 - tx)
        cos_i = np.abs(np.einsum("pk,pk->p", dep[:, :2], Nw[wi]))
        amp = self._amp(L, fresnel(cos_i, self.cfg.wall_eps_r))
        add(ri, amp, L, dep, self._unit(Q3 - rx[ri]), "refl1")

    # ------------------------------------------------------------ 2nd order
    def _refl2(self, tx, rx, add, pair_chunk=1500):
        P0, S, N, H = self.P0, self.S, self.N, self.H
        st = np.einsum("wk,wk->w", tx[:2] - P0, N)
        w1s = np.where(st > 1e-6)[0]
        if len(w1s) == 0:
            return
        I1 = tx[None, :2] - 2 * st[w1s, None] * N[w1s]
        # candidate pairs (w1, w2): w2 partly in front of w1 and image I1 in front of w2
        A = np.einsum("wvk,wk->wv", P0[None] - P0[w1s][:, None], N[w1s]) > 1e-6
        B = np.einsum("wvk,wk->wv", self.P1[None] - P0[w1s][:, None], N[w1s]) > 1e-6
        s2 = np.einsum("wvk,vk->wv", I1[:, None] - P0[None], N)        # I1 rel. to w2
        ok = (A | B) & (s2 > 1e-6)
        ok[np.arange(len(w1s)), w1s] = False
        a_idx, w2 = np.where(ok)
        if len(a_idx) == 0:
            return
        w1 = w1s[a_idx]
        I1p = I1[a_idx]
        I2 = I1p - 2 * s2[a_idx, w2][:, None] * N[w2]
        rx2 = rx[:, :2]
        SS = np.einsum("wk,wk->w", S, S)
        for c in range(0, len(w1), pair_chunk):
            sl = slice(c, c + pair_chunk)
            a1, a2, i1, i2 = w1[sl], w2[sl], I1p[sl], I2[sl]
            sr = np.einsum("rpk,pk->rp", rx2[:, None] - P0[a2][None], N[a2])
            dv = rx2[:, None] - i2[None]
            den = np.einsum("rpk,pk->rp", dv, N[a2])
            with np.errstate(divide="ignore", invalid="ignore"):
                t2 = np.einsum("pk,pk->p", P0[a2] - i2, N[a2])[None] / den
            Q2 = i2[None] + t2[..., None] * dv
            u2 = np.einsum("rpk,pk->rp", Q2 - P0[a2][None], S[a2]) / SS[a2][None]
            m = (sr > 1e-6) & (t2 > 0) & (t2 < 1) & (u2 > 0) & (u2 < 1)
            if not m.any():
                continue
            ri, pi = np.where(m)
            q2 = Q2[ri, pi]
            j1, j2, ii1 = a1[pi], a2[pi], i1[pi]
            dv1 = q2 - ii1
            den1 = np.einsum("pk,pk->p", dv1, N[j1])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = np.einsum("pk,pk->p", P0[j1] - ii1, N[j1]) / den1
            q1 = ii1 + t1[:, None] * dv1
            u1 = np.einsum("pk,pk->p", q1 - P0[j1], S[j1]) / SS[j1]
            D = np.linalg.norm(rx2[ri] - i2[pi], axis=1)
            s1 = np.linalg.norm(q1 - ii1, axis=1)
            s2_ = t2[ri, pi] * D
            dz = rx[ri, 2] - tx[2]
            z1 = tx[2] + dz * s1 / D
            z2 = tx[2] + dz * s2_ / D
            g = (t1 > 0) & (t1 < 1) & (u1 > 0) & (u1 < 1) & (z1 < H[j1]) & (z2 < H[j2]) & (z1 > 0) & (z2 > 0)
            if not g.any():
                continue
            ri, j1, j2 = ri[g], j1[g], j2[g]
            Q1 = np.concatenate([q1[g], z1[g, None]], 1)
            Q2_ = np.concatenate([q2[g], z2[g, None]], 1)
            L = np.sqrt(D[g] ** 2 + dz[g] ** 2)
            # cheap power pre-filter before blockage tests
            amp0 = self.lam / (4 * np.pi * L)
            keep = amp0 ** 2 * 0.5 >= self.min_gain
            ri, j1, j2, Q1, Q2_, L = ri[keep], j1[keep], j2[keep], Q1[keep], Q2_[keep], L[keep]
            if len(ri) == 0:
                continue
            txr = np.repeat(tx[None], len(ri), 0)
            good = ~(self.blocked(txr, Q1) | self.blocked(Q1, Q2_) | self.blocked(Q2_, rx[ri]))
            if not good.any():
                continue
            ri, j1, j2, Q1, Q2_, L = ri[good], j1[good], j2[good], Q1[good], Q2_[good], L[good]
            d1 = self._unit(Q1 - tx)
            d2 = self._unit(Q2_ - Q1)
            G1 = fresnel(np.einsum("pk,pk->p", d1[:, :2], N[j1]), self.cfg.wall_eps_r)
            G2 = fresnel(np.einsum("pk,pk->p", d2[:, :2], N[j2]), self.cfg.wall_eps_r)
            add(ri, self._amp(L, G1 * G2), L, d1, self._unit(Q2_ - rx[ri]), "refl2")

    # ------------------------------------------------------------ diffraction
    def _diffraction(self, tx, rx, shadow, add):
        if len(shadow) == 0:
            return
        C, Hc = self.s.corners, self.s.corner_h
        rxs = rx[shadow]
        d1h = np.linalg.norm(C - tx[:2], axis=1)                         # (K,)
        d2h = np.linalg.norm(rxs[:, None, :2] - C[None], axis=-1)       # (R,K)
        ze = tx[2] + (rxs[:, None, 2] - tx[2]) * d1h[None] / (d1h[None] + d2h)
        ok = ze < Hc[None]
        ri, ki = np.where(ok)
        E = np.concatenate([C[ki], ze[ri, ki, None]], 1)
        v1 = E - tx
        v2 = rxs[ri] - E
        d1 = np.linalg.norm(v1, axis=1); d2 = np.linalg.norm(v2, axis=1)
        cosa = np.clip(np.einsum("pk,pk->p", v1, v2) / (d1 * d2), -1, 1)
        alpha = np.arccos(cosa)
        nu = alpha * np.sqrt(2 * d1 * d2 / (self.lam * (d1 + d2)))
        coef = 10 ** (-knife_edge_loss_db(nu) / 20)
        L = d1 + d2
        pw = (coef * self.lam / (4 * np.pi * L)) ** 2
        keep = (pw >= self.min_gain) & (alpha < np.radians(120))
        ri, E, L, coef, v1, v2 = ri[keep], E[keep], L[keep], coef[keep], v1[keep], v2[keep]
        if len(ri) == 0:
            return
        good = ~(self.blocked(np.repeat(tx[None], len(ri), 0), E) | self.blocked(E, rxs[ri]))
        ri, E, L, coef, v1, v2 = ri[good], E[good], L[good], coef[good], v1[good], v2[good]
        add(shadow[ri], self._amp(L, coef), L, self._unit(v1), self._unit(-v2), "diff")
