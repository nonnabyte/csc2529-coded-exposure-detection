"""Tendero & Morel (JMIV 2016), Theorem 1: MSE of an analog flutter shutter.

For a 1D band-limited scene moving at a known constant v (px / frame) and the
unbiased linear inverse filter,

    MSE(alpha) = 1/(2 pi) * int_{-pi}^{pi} (||alpha||_1 mu + sigma_r^2) / |alpha_hat(xi v)|^2 d xi

(thermal noise set to 0). Time is in frames; a binary code c over M slots gives
alpha(t) = c_k on [k/M, (k+1)/M), so ||alpha||_1 = sum(c)/M and
alpha_hat(w) = (1/M) sinc(w / 2M) sum_k c_k exp(-i w (k + 1/2) / M), sinc(x) = sin(x)/x.
mu = J (mean electrons per pixel per full-open frame), matching src/capture.py.

`gain_over_best_snapshot` is the predicted RMSE ratio of the best contiguous
exposure to the code (> 1: the code should win); the theorem bounds it by
about 1.18 for any code. Codes whose transfer function has a zero in the band
are not invertible by a linear filter (MSE = inf).
"""
import numpy as np

XI = np.linspace(-np.pi, np.pi, 4001)


def alpha_hat(code, w):
    c = np.asarray(code, float).ravel()
    M = len(c)
    k = np.arange(M) + 0.5
    phase = np.exp(-1j * np.outer(w, k) / M) @ c
    return np.sinc(w / (2 * M) / np.pi) * phase / M      # np.sinc(x) = sin(pi x)/(pi x)


def mse(code, J, v, sigma_r, tiny=1e-12):
    c = np.asarray(code, float).ravel()
    l1 = c.sum() / len(c)
    if l1 == 0:
        return np.inf
    power = np.abs(alpha_hat(c, XI * v)) ** 2
    if power.min() < tiny * l1 ** 2:
        return np.inf
    return float(np.trapezoid((l1 * J + sigma_r ** 2) / power, XI) / (2 * np.pi))


def best_snapshot(M, J, v, sigma_r):
    """(length, MSE) of the best centred contiguous exposure."""
    out = []
    for k in range(1, M + 1):
        c = np.zeros(M)
        c[(M - k) // 2:(M - k) // 2 + k] = 1
        out.append((k, mse(c, J, v, sigma_r)))
    return min(out, key=lambda t: t[1])


def gain_over_best_snapshot(code, J, v, sigma_r):
    """Predicted RMSE ratio best-snapshot / code (Tendero & Morel's R)."""
    c = np.asarray(code, float).ravel()
    _, m_snap = best_snapshot(len(c), J, v, sigma_r)
    m_code = mse(c, J, v, sigma_r)
    if np.isinf(m_code):
        return 0.0
    return float(np.sqrt(m_snap / m_code))


def code_stats(code):
    """Open fraction, number of on/off transitions, min |DFT| (Raskar's criterion)."""
    c = np.asarray(code, float).ravel()
    return {"open_frac": float(c.mean()), "transitions": int(np.abs(np.diff(c)).sum()),
            "min_abs_dft": float(np.abs(np.fft.fft(c)).min())}
