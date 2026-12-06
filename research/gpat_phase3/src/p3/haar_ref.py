"""Independent orthonormal Haar level-1 reference (numpy float64, explicit 2x2 block formulas; no ptwt/pywt).

For a 2x2 block [[a, b], [c, d]] (rows = height y, columns = width x):
    A  = (a + b + c + d) / 2      approximation (2 x block mean)
    R  = (a + b - c - d) / 2      row difference  -> responds to variation along y (horizontal stripes / edges)
    C  = (a - b + c - d) / 2      column difference -> responds to variation along x (vertical stripes / edges)
    D  = (a - b - c + d) / 2      diagonal
The production mapping (ptwt cA/cH/cV/cD -> LL/LH/HL/HH) is identified against these by P3.01, including signs.
"""
from __future__ import annotations

import numpy as np


def forward(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        raise ValueError('even spatial size required')
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return ((a + b + c + d) / 2.0, (a + b - c - d) / 2.0, (a - b + c - d) / 2.0, (a - b - c + d) / 2.0)


def inverse(A, R, C, D):
    A, R, C, D = (np.asarray(t, dtype=np.float64) for t in (A, R, C, D))
    out = np.empty(A.shape[:-2] + (A.shape[-2] * 2, A.shape[-1] * 2), dtype=np.float64)
    out[..., 0::2, 0::2] = (A + R + C + D) / 2.0
    out[..., 0::2, 1::2] = (A + R - C - D) / 2.0
    out[..., 1::2, 0::2] = (A - R + C - D) / 2.0
    out[..., 1::2, 1::2] = (A - R - C + D) / 2.0
    return out


def block_means(x):
    x = np.asarray(x, dtype=np.float64)
    return (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) / 4.0


def matrix_1d(n):
    """Orthonormal 1-D Haar analysis matrix [n, n] (rows: n/2 low-pass, then n/2 high-pass)."""
    m = np.zeros((n, n))
    s = 1.0 / np.sqrt(2.0)
    for k in range(n // 2):
        m[k, 2 * k] = m[k, 2 * k + 1] = s
        m[n // 2 + k, 2 * k] = s
        m[n // 2 + k, 2 * k + 1] = -s
    return m
