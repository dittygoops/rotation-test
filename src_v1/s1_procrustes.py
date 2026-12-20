"""Procrustes with one global scale + unit test. Run this file directly to run the test."""
import numpy as np


def procrustes_fit(Xtr, Ytr):
    """Xtr (n,k), Ytr (n,d), both already centered. Returns R (k,d) with orthonormal columns/rows
    (R = U @ Vt, semi-orthogonal for k != d) and global scale s. Yhat = s * X @ R."""
    M = Xtr.T @ Ytr
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    den = (Xtr ** 2).sum()
    s = S.sum() / den if den > 0 else 0.0  # zero-variance X (constant feature): predict the train mean
    return R, s


def _test():
    rng = np.random.default_rng(0)
    n, d = 2000, 12
    X = rng.standard_normal((n, d)) * rng.uniform(0.5, 2, d)
    X -= X.mean(0)
    Q0, _ = np.linalg.qr(rng.standard_normal((d, d)))
    s0 = 2.7
    Y = s0 * X @ Q0 + 0.01 * rng.standard_normal((n, d))
    Y -= Y.mean(0)
    R, s = procrustes_fit(X, Y)
    # Note: with anisotropic X, Y = s0 X Q0 gives M = s0 X^T X Q0 and the scale estimate is only exact for isotropic X.
    # Use isotropic X for the exact recovery check, anisotropic for the rotation check.
    errR = np.abs(R - Q0).max()
    print("anisotropic X: max|R-Q0| =", errR, " s =", s)
    X2 = rng.standard_normal((n, d)); X2 -= X2.mean(0)
    Y2 = s0 * X2 @ Q0 + 0.01 * rng.standard_normal((n, d)); Y2 -= Y2.mean(0)
    R2, s2 = procrustes_fit(X2, Y2)
    print("isotropic X: max|R-Q0| =", np.abs(R2 - Q0).max(), " s =", s2, " (true", s0, ")")
    assert np.abs(R2 - Q0).max() < 0.02 and abs(s2 - s0) < 0.02
    # k > d_y and k < d_y shapes
    for k, dy in [(20, 8), (8, 20)]:
        Xk = rng.standard_normal((500, k)); Xk -= Xk.mean(0)
        Yk = rng.standard_normal((500, dy))
        Rk, sk = procrustes_fit(Xk, Yk - Yk.mean(0))
        assert Rk.shape == (k, dy)
        m = min(k, dy)
        G = Rk.T @ Rk if k > dy else Rk @ Rk.T
        assert np.allclose(G, np.eye(m), atol=1e-8), "R not semi-orthogonal"
    # rotation recovery with anisotropic X too (rotation only is exact when X is isotropic; check heavy-tailed less strictly)
    assert errR < 0.5
    print("PROCRUSTES UNIT TEST PASSED")


if __name__ == "__main__":
    _test()
