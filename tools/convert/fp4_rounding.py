"""The NVFP4 / FP8 / BF16 roundings the qwen35 converter writes (split from checkpoint_qwen35.py): codes, group scales
and tensor scales of an NVFP4 matrix (fp4q_*), E4M3 rows with a scale per row (f8q_*), and the NVFP4_PLANES scale tiles."""
from __future__ import annotations

import numpy as np

# the E4M3 / UE4M3 / E2M1 roundings and fp4q_rows are upstream's (fp8_fp4_codecs), re-exported for the converters
from fp8_fp4_codecs import E4M3, UE4M3, FP4Q_STEPS, e2m1_round, e4m3_round, fp4q_rows, ue4m3_round  # noqa: F401

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def f8q_row_scales(amax: np.ndarray) -> np.ndarray:
    """Rows' FP32 scales for E4M3 codes: amax / 448 (a row's largest |value| maps to the largest code), 1 for a zero row."""
    s = amax.astype(np.float32) / np.float32(448)
    return np.where(s > 0, s, np.float32(1)).astype(np.float32)


def fp4q_global(amax: float) -> np.float32:
    """The tensor scale of a matrix rounded to NVFP4: its largest |value| maps to E2M1 6 at the largest UE4M3 scale."""
    return np.float32(amax) / np.float32(6.0 * 448.0) if amax > 0 else np.float32(1)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float64 values -> BF16 bits, to nearest with ties to even, rounded once (no subnormals: rows of weights)."""
    m, e = np.frexp(x)
    y = np.ldexp(np.round(m * 256.0), e - 8).astype(np.float32)   # 8 significant bits: exact in float32
    return (y.view(np.uint32) >> 16).astype("<u2")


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
