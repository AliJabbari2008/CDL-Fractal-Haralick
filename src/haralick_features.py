import numpy as np
try:
    from skimage.feature import graycomatrix, graycoprops
except Exception:
    # Some versions use 'grey*' names
    from skimage.feature import greycomatrix as graycomatrix, greycoprops as graycoprops

def haralick_features(img_uint8, distances=(1,2,4), angles=(0, np.pi/4, np.pi/2, 3*np.pi/4), levels=32):
    P = graycomatrix(img_uint8, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
    feats = []
    energy = graycoprops(P, 'energy')
    contrast = graycoprops(P, 'contrast')
    homogeneity = graycoprops(P, 'homogeneity')
    correlation = graycoprops(P, 'correlation')
    with np.errstate(divide='ignore', invalid='ignore'):
        entropy_matrix = -P * np.log(P + 1e-12)
    entropy = entropy_matrix.sum(axis=(0,1))
    def agg(x): return np.array([x.mean(), x.std()])
    feats.extend(agg(energy).tolist())
    feats.extend(agg(contrast).tolist())
    feats.extend(agg(correlation).tolist())
    feats.extend(agg(homogeneity).tolist())
    feats.extend(agg(entropy).tolist())
    return np.array(feats, dtype=np.float32)