"""The NVFP4 / FP8 / BF16 roundings the qwen35 converter writes (split from checkpoint_qwen35.py): codes, group scales
and tensor scales of an NVFP4 matrix (fp4q_*), E4M3 rows with a scale per row (f8q_*), and the NVFP4_PLANES scale tiles."""
from __future__ import annotations

import numpy as np

import model_sections as S

E4M3 = S.fp8_e4m3_table()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
UE4M3 = E4M3[:127].astype(np.float32)     # the finite non-negative codes, ascending


def f8q_row_scales(amax: np.ndarray) -> np.ndarray:
    """Rows' FP32 scales for E4M3 codes: amax / 448 (a row's largest |value| maps to the largest code), 1 for a zero row."""
    s = amax.astype(np.float32) / np.float32(448)
    return np.where(s > 0, s, np.float32(1)).astype(np.float32)


def e4m3_round(x: np.ndarray) -> np.ndarray:
    """float64 values -> E4M3 codes, to nearest with ties to the even code, saturating at 448 (no -0)."""
    c = ue4m3_round(np.abs(x))
    return c | np.where((x < 0) & (c > 0), 0x80, 0).astype(np.uint8)


def fp4q_global(amax: float) -> np.float32:
    """The tensor scale of a matrix rounded to NVFP4: its largest |value| maps to E2M1 6 at the largest UE4M3 scale."""
    return np.float32(amax) / np.float32(6.0 * 448.0) if amax > 0 else np.float32(1)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float64 values -> BF16 bits, to nearest with ties to even, rounded once (no subnormals: rows of weights)."""
    m, e = np.frexp(x)
    y = np.ldexp(np.round(m * 256.0), e - 8).astype(np.float32)   # 8 significant bits: exact in float32
    return (y.view(np.uint32) >> 16).astype("<u2")


def ue4m3_round(x: np.ndarray) -> np.ndarray:
    """Non-negative float32 values -> UE4M3 codes, to nearest with ties to the even code, saturating at 448."""
    x = np.minimum(x, np.float32(448))
    i = np.clip(np.searchsorted(UE4M3, x), 1, 126)
    lo, hi = UE4M3[i - 1], UE4M3[i]
    up = (x - lo > hi - x) | ((x - lo == hi - x) & (i % 2 == 0))
    return np.where(up, i, i - 1).astype(np.uint8)


def e2m1_round(x: np.ndarray) -> np.ndarray:
    """float32 values -> E2M1 codes, to nearest with ties to the even code, saturating (as nvfp4_planes.cu rounds)."""
    a = np.abs(x)
    c = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)).astype(np.uint8)
    return c | np.where((x < 0) & (c > 0), 8, 0).astype(np.uint8)


FP4Q_STEPS = range(-8, 17)    # UE4M3 codes tried around amax / 6 per group: half to four times that scale


def fp4q_rows(x: np.ndarray, gs: np.float32, col_weight: np.ndarray | None = None):
    """Rows [rows, K] (float32) -> (E2M1 codes [rows, K / 2], UE4M3 scales [rows, K / 16]): each 16-value group takes the
    scale of least squared error among the UE4M3 codes near amax / (6 gs) (the first such when tied, amax / 6 first).
    `col_weight` [K] (float32), when given, weighs each column's squared error (the mean square of its input)."""
    rows, K = x.shape
    g = x.reshape(rows, K // 16, 16)
    cw = None if col_weight is None else np.asarray(col_weight, np.float32).reshape(1, K // 16, 16)
    c0 = ue4m3_round(np.abs(g).max(-1) / (np.float32(6) * gs)).astype(np.int32)
    best_err = best_code = None
    for d in sorted(FP4Q_STEPS, key=abs):
        c = np.clip(c0 + d, 0, 126)
        sd = UE4M3[c] * gs
        inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
        q = e2m1_round(g * inv[..., None])
        e2 = (E2M1[q].astype(np.float32) * sd[..., None] - g) ** 2
        err = (e2 if cw is None else e2 * cw).sum(-1)
        if best_err is None:
            best_err, best_code = err, c
        else:
            better = err < best_err
            best_err, best_code = np.where(better, err, best_err), np.where(better, c, best_code)
    sd = UE4M3[best_code] * gs
    inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
    q = e2m1_round(g * inv[..., None]).reshape(rows, K)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), best_code.astype(np.uint8)


def fp4q_gptq(x: np.ndarray, gs: np.float32, hessian: np.ndarray, damp: float = 0.01, block: int = 128):
    """fp4q_rows with error feedback (GPTQ): columns are rounded in order and each one's error, through the inverse
    Cholesky factor of `hessian` [K, K] (the second moment of the inputs, damped by `damp` x its mean diagonal), moves
    the columns not yet rounded. A 16-value group's scale is fp4q_rows' (its error weighed by the diagonal) on the
    group's values as they stand when the group is reached."""
    rows, K = x.shape
    w = np.array(x, np.float32)
    h = np.array(hessian, np.float64)
    dead = np.diag(h) <= 0
    h[dead, dead] = 1
    h += damp * np.mean(np.diag(h)) * np.eye(K)
    hinv = np.linalg.cholesky(np.linalg.inv(h)).T.astype(np.float32)        # upper triangular
    dg = np.diag(h).astype(np.float32)
    codes, scales = np.empty((rows, K), np.uint8), np.empty((rows, K // 16), np.uint8)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        w1, e1, hi = w[:, i1:i2].copy(), np.zeros((rows, i2 - i1), np.float32), hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % 16 == 0:
                sc = fp4q_rows(w1[:, i:i + 16], gs, dg[c:c + 16])[1][:, 0]
                scales[:, c // 16] = sc
                sd = UE4M3[sc] * gs
                inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
            q = e2m1_round(w1[:, i] * inv)
            codes[:, c] = q
            err = (w1[:, i] - E2M1[q].astype(np.float32) * sd) / hi[i, i]
            w1[:, i:] -= np.outer(err, hi[i, i:])
            e1[:, i] = err
        w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8), scales


def nvfp4_scale_tiles(sc: np.ndarray) -> np.ndarray:
    """UE4M3 scales [rows, K/16] (rows in 128s) -> the NVFP4_PLANES scale tiles: per 128 rows and 4 groups a 512-byte tile
    (tiles row-block major), byte (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4 (include/basalt/kernels/nvfp4_planes.hpp)."""
    rows, groups = sc.shape
    return np.ascontiguousarray(sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)).reshape(-1)
