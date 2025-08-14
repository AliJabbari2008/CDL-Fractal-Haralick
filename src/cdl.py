import numpy as np
from sklearn.decomposition import MiniBatchDictionaryLearning
from skimage.util import view_as_windows
from scipy.signal import correlate2d

def extract_patches(img, patch_size=8, max_patches=2000, random_state=0):
    patches = view_as_windows(img, (patch_size, patch_size))
    H, W, _, _ = patches.shape
    patches = patches.reshape(H*W, patch_size*patch_size)
    rng = np.random.default_rng(random_state)
    if patches.shape[0] > max_patches:
        idx = rng.choice(patches.shape[0], size=max_patches, replace=False)
        patches = patches[idx]
    patches = patches - patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1, keepdims=True) + 1e-8
    patches = patches / norms
    return patches

def learn_cdl_filters(images, n_filters=32, patch_size=8, alpha=1.0, n_iter=400, random_state=0):
    X = []
    for img in images:
        X.append(extract_patches(img, patch_size=patch_size, max_patches=4000, random_state=random_state))
    X = np.vstack(X)
    dict_learner = MiniBatchDictionaryLearning(
        n_components=n_filters, alpha=alpha, n_iter=n_iter, batch_size=256,
        transform_algorithm="lasso_lars", random_state=random_state, verbose=False
    )
    D = dict_learner.fit(X).components_
    filters = D.reshape(n_filters, patch_size, patch_size)
    for k in range(n_filters):
        n = np.linalg.norm(filters[k]) + 1e-8
        filters[k] = filters[k] / n
    return filters

def cdl_feature_map(img, filters, stride=2):
    feats = []
    for f in filters:
        resp = correlate2d(img, f, mode='valid')
        resp = resp[::stride, ::stride]
        a = np.abs(resp)
        feats.extend([a.mean(), a.std(), a.max()])
    return np.array(feats, dtype=np.float32)