import numpy as np
from skimage import data, color, transform
from skimage.io import imread
from pathlib import Path

def to_gray(img):
    return color.rgb2gray(img) if img.ndim == 3 else img

def rescale_to(img, size=256):
    img = to_gray(img)
    if img.dtype.kind in ['u','i']:
        import numpy as np
        img = img.astype(np.float32) / np.iinfo(img.dtype).max
    return transform.resize(img, (size, size), anti_aliasing=True)

def add_gaussian_noise(img, sigma=0.05, clip=True, seed=None):
    rng = np.random.default_rng(seed)
    noisy = img + rng.normal(0, sigma, size=img.shape)
    return np.clip(noisy, 0.0, 1.0) if clip else noisy

def load_builtin_textures(size=256):
    candidates = []
    try: candidates.append(("brick", rescale_to(data.brick(), size)))
    except Exception: pass
    try: candidates.append(("grass", rescale_to(data.grass(), size)))
    except Exception: pass
    try: candidates.append(("gravel", rescale_to(data.gravel(), size)))
    except Exception: pass
    candidates.append(("camera", rescale_to(data.camera(), size)))
    candidates.append(("coins",  rescale_to(data.coins(), size)))
    return candidates

def load_textures_from_folder(folder, size=256):
    folder = Path(folder)
    textures = []
    if not folder.exists(): return textures
    for p in folder.glob("*"):
        if p.suffix.lower() in [".png",".jpg",".jpeg",".bmp",".tif",".tiff",".gif"]:
            try:
                img = imread(str(p))
                textures.append((p.stem, rescale_to(img, size)))
            except Exception: pass
    return textures

def quantize_image(img, levels=32):
    img = np.clip(img, 0, 1)
    return (img * (levels-1) + 1e-6).astype(np.uint8)