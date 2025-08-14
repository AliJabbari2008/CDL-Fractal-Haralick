import numpy as np
from sklearn.decomposition import MiniBatchDictionaryLearning
from skimage.util import view_as_windows
from scipy.signal import correlate2d

def extract_patches(img, patch_size=8, max_patches=1500, random_state=0):
    patches = view_as_windows(img, (patch_size, patch_size))
    H, W, _, _ = patches.shape
    patches = patches.reshape(H * W, patch_size * patch_size)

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
        X.append(extract_patches(img, patch_size=patch_size, max_patches=1500, random_state=random_state))
    X = np.vstack(X)

    # Use a faster transform solver; try new sklearn param name first, then old.
    kwargs = dict(
        n_components=n_filters,
        alpha=alpha,
        batch_size=256,
        transform_algorithm="lasso_cd",  # faster than lasso_lars
        transform_alpha=0.1,             # sparsity strength
        random_state=random_state,
        verbose=False,
    )
    try:
        dict_learner = MiniBatchDictionaryLearning(max_iter=n_iter, **kwargs)  # new sklearn
    except TypeError:
        dict_learner = MiniBatchDictionaryLearning(n_iter=n_iter, **kwargs)    # old sklearn

    D = dict_learner.fit(X).components_
    filters = D.reshape(n_filters, patch_size, patch_size)
    norms = np.linalg.norm(filters.reshape(n_filters, -1), axis=1) + 1e-8
    filters = filters / norms[:, None, None]
    return filters

def cdl_feature_map(img, filters, stride=2):
    feats = []
    for f in filters:
        resp = correlate2d(img, f, mode='valid')
        resp = resp[::stride, ::stride]
        a = np.abs(resp)
        feats.extend([a.mean(), a.std(), a.max()])
    return np.array(feats, dtype=np.float32)
