import numpy as np

def boxcount(Z, k):
    S = np.add.reduceat(
        np.add.reduceat(Z, np.arange(0, Z.shape[0], k), axis=0),
        np.arange(0, Z.shape[1], k), axis=1)
    return np.count_nonzero((S > 0) & (S < k*k))

def fractal_dimension(img, threshold=None, min_box=2):
    """Estimate fractal dimension via box-counting.
    Parameters
    ----------
    img : np.ndarray
        2D image in [0,1].
    threshold : float or None
        If None, uses image mean to binarize.
    min_box : int
        Smallest box size (power of two).
    Returns
    -------
    float
        Slope of the log-log box-counting line (fractal dimension).
    """
    Z = img.copy()
    if threshold is None:
        threshold = Z.mean()
    Z = (Z < threshold).astype(np.uint8)
    assert Z.ndim == 2
    p = min(Z.shape)
    n = 2**int(np.floor(np.log2(p)))
    Z = Z[:n, :n]
    sizes = 2**np.arange(int(np.log2(n)), int(np.log2(min_box))-1, -1)
    counts = []
    for k in sizes:
        c = boxcount(Z, k)
        if c == 0: c = 1e-9
        counts.append(c)
    logsizes = np.log(1.0/sizes.astype(np.float64))
    logcounts = np.log(np.array(counts, dtype=np.float64))
    coeffs = np.polyfit(logsizes, logcounts, 1)
    return coeffs[0]