import numpy as np
from scipy.signal import filtfilt, lfilter


# --------------------------
# QR factorization (arqrIn)
# --------------------------
def arqr_in(v: np.ndarray, p: int, mcor: int):
    v = np.asarray(v, dtype=float)
    n, m = v.shape
    ne = n - p
    if ne <= 0:
        raise ValueError("Time series too short for requested AR order.")
    npred = m * p + mcor
    q = npred + m

    # Build regression matrix K = [u | v_rhs]
    K = np.zeros((ne, q), dtype=float)
    if mcor == 1:
        K[:, 0] = 1.0
    for j in range(1, p + 1):
        cols = slice(mcor + m * (j - 1), mcor + m * j)
        K[:, cols] = v[p - j : n - j, :]
    K[:, npred : npred + m] = v[p:n, :]

    # Regularized QR (Higham's delta)
    delta = (q**2 + q + 1) * np.finfo(float).eps
    scale = np.sqrt(delta) * np.sqrt((K**2).sum(axis=0))
    K_reg = np.vstack([K, np.diag(scale)])
    _, R_full = np.linalg.qr(K_reg, mode="reduced")
    R = np.triu(R_full[:q, :q])
    return R, scale


# --------------------------
# Order criteria (arordIn)
# --------------------------
def arord_in(R: np.ndarray, m: int, mcor: int, ne: int, pmin: int, pmax: int):
    if pmax < pmin:
        raise ValueError("pmax must be >= pmin.")
    imax = pmax - pmin + 1
    sbc = np.zeros(imax)
    fpe = np.zeros(imax)
    logdp = np.zeros(imax)
    np_list = np.zeros(imax, dtype=int)

    np_list[-1] = m * pmax + mcor
    idx = np_list[-1]
    R22 = R[idx : idx + m, idx : idx + m]
    invR22 = np.linalg.inv(R22)
    Mp = invR22 @ invR22.T
    logdp[-1] = 2.0 * np.log(np.abs(np.prod(np.diag(R22))))

    i = imax - 1
    for p in range(pmax, pmin - 1, -1):
        np_list[i] = m * p + mcor
        if p < pmax:
            np_prev = np_list[i]
            Rp = R[np_prev : np_prev + m, idx : idx + m]
            L = np.linalg.cholesky(np.eye(m) + Rp @ Mp @ Rp.T)
            N = np.linalg.solve(L, Rp @ Mp)
            Mp = Mp - N.T @ N
            logdp[i] = logdp[i + 1] + 2.0 * np.log(np.abs(np.prod(np.diag(L))))
        sbc[i] = logdp[i] / m - np.log(ne) * (ne - np_list[i]) / ne
        fpe[i] = logdp[i] / m - np.log(ne * (ne - np_list[i]) / (ne + np_list[i]))
        i -= 1
    return sbc, fpe, logdp, np_list


# -----------------
# Main fit (arfit)
# -----------------
def arfit_in(
    v: np.ndarray,
    pmin: int,
    pmax: int,
    selector: str = "sbc",
    no_const: str | None = None,
):
    v = np.asarray(v, dtype=float)
    n, m = v.shape
    if pmax < pmin:
        raise ValueError("pmax must be >= pmin.")
    mcor = 0 if no_const == "zero" else 1

    ne = n - pmax
    npmax = m * pmax + mcor
    if ne <= npmax:
        raise ValueError("Time series too short.")

    R, scale = arqr_in(v, pmax, mcor)
    sbc, fpe, _, _ = arord_in(R, m, mcor, ne, pmin, pmax)

    crit = sbc if selector.lower() == "sbc" else fpe
    iopt = int(np.argmin(crit))
    popt = pmin + iopt
    npopt = m * popt + mcor

    R11 = R[:npopt, :npopt]
    R12 = R[:npopt, npmax : npmax + m]
    R22 = R[npopt : npmax + m, npmax : npmax + m]

    if npopt > 0:
        if mcor == 1:
            con = (np.max(scale[1 : npmax + m]) / scale[0]) if scale[0] != 0 else 1.0
            R11 = R11.copy()
            R11[:, 0] *= con
        Aaug = np.linalg.solve(R11, R12).T
        if mcor == 1:
            w = Aaug[:, 0] * con
            A = Aaug[:, 1:]
        else:
            w = np.zeros(m)
            A = Aaug
    else:
        w = np.zeros(m)
        A = np.zeros((m, 0))

    dof = ne - npopt
    C = (R22.T @ R22) / dof

    if npopt > 0:
        invR11 = np.linalg.inv(R11)
        if mcor == 1:
            invR11 = invR11.copy()
            invR11[0, :] *= con
        Uinv = invR11 @ invR11.T
        th = np.zeros((Uinv.shape[0] + 1, Uinv.shape[1]))
        th[0, 0] = dof
        th[1:, :] = Uinv
    else:
        th = np.array([[dof]])

    return w, A, C, sbc, fpe, th


# -----------------------
# Burg AR (univariate)
# -----------------------
def _burg_ar_univariate(x: np.ndarray, order: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    N = x.size
    if order >= N - 1:
        raise ValueError("AR order must be less than len(x)-1 for Burg.")
    ef = x[1:].copy()
    eb = x[:-1].copy()
    a = np.zeros(order, dtype=float)
    for k in range(order):
        num = -2.0 * np.dot(eb, ef)
        den = np.dot(ef, ef) + np.dot(eb, eb)
        gamma = 0.0 if den == 0 else num / den
        if k > 0:
            a[:k] = a[:k] + gamma * a[k - 1 :: -1]
        a[k] = gamma
        ef, eb = ef[1:] + gamma * eb[1:], eb[:-1] + gamma * ef[:-1]
    A = np.empty(order + 1)
    A[0] = 1.0
    A[1:] = -a
    return A


# -----------------------
# Zero-phase FIR apply
# -----------------------
def filter0_in(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Strict zero-phase filtering via filtfilt (FIR b, a=1).
    Works for 1D or column-wise for 2D inputs.
    """
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return filtfilt(b, [1.0], x, method="gust")
    y = np.empty_like(x, dtype=float)
    for i in range(x.shape[1]):
        y[:, i] = filtfilt(b, [1.0], x[:, i], method="gust")
    return y


# -----------------------
# Whiten signal (main)
# -----------------------
def whiten_signal_in(
    x: np.ndarray,
    window: int | None = None,
    common_ar: bool = True,
    ar_model: np.ndarray | None = None,
    ar_order: int = 1,
    artype: int = 1,
):
    """
    Whitening using AR model A(z) = 1 - sum_k a_k z^-k (numerator),
    applied with zero-phase filtering (filtfilt).

    artype=1: estimate per segment via arfit_in (fixed order = ar_order, zero-mean).
    artype=2: estimate via Burg per segment.
    common_ar=True: one AR model shared across channels & segments.
    """
    x = np.asarray(x, dtype=float)
    transposed = False
    if x.ndim != 2:
        raise ValueError("x must be 2D.")
    if x.shape[0] < x.shape[1]:
        x = x.T
        transposed = True

    nT, nCh = x.shape
    y = np.zeros_like(x)

    # Build segments
    if window is None:
        segs = [(0, nT)]
    else:
        segs = []
        nwin = nT // window + 1
        for w in range(nwin):
            s = w * window
            e = min(s + window, nT)
            segs.append((s, e))
            if e == nT:
                break

    def _fit_A(sig: np.ndarray) -> np.ndarray:
        if artype == 1:
            v = sig.reshape(-1, 1)
            _, Acoef, *_ = arfit_in(
                v, ar_order, ar_order, selector="sbc", no_const="zero"
            )
            return np.concatenate([[1.0], -Acoef.ravel()])
        elif artype == 2:
            return _burg_ar_univariate(sig, ar_order)
        else:
            raise ValueError("artype must be 1 (arfit) or 2 (Burg).")

    A_used = None

    for s, e in segs:
        if ar_model is not None:
            A = np.asarray(ar_model, dtype=float)
            A_used = A
            for ch in range(nCh):
                y[s:e, ch] = filter0_in(A, x[s:e, ch])
        else:
            if common_ar:
                if A_used is None:
                    A_used = _fit_A(x[s:e, 0])
                for ch in range(nCh):
                    y[s:e, ch] = filter0_in(A_used, x[s:e, ch])
            else:
                for ch in range(nCh):
                    A = _fit_A(x[s:e, ch])
                    A_used = A
                    y[s:e, ch] = filter0_in(A, x[s:e, ch])

    if transposed:
        y = y.T
    return y, (A_used if A_used is not None else np.array([1.0]))
