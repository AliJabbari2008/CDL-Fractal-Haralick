import argparse, time, numpy as np, pandas as pd
from pathlib import Path
from skimage.util import img_as_float
from sklearn.model_selection import train_test_split

from utils import load_builtin_textures, load_textures_from_folder, add_gaussian_noise, quantize_image
from fractal_features import fractal_dimension
from haralick_features import haralick_features
from cdl import learn_cdl_filters, cdl_feature_map
from classification import train_eval_classifier

def build_features(images, filters, glcm_levels=32):
    X = []
    for img in images:
        fd = fractal_dimension(img)
        q = quantize_image(img, levels=glcm_levels)
        har = haralick_features(q, levels=glcm_levels)
        cdl = cdl_feature_map(img, filters)
        X.append(np.concatenate([[fd], har, cdl]))
    return np.vstack(X)

def main(args):
    textures = load_textures_from_folder(args.texture_folder, size=args.size)
    if len(textures) == 0:
        textures = load_builtin_textures(size=args.size)
    names, imgs = zip(*textures)
    imgs = [img_as_float(im) for im in imgs]
    labels = np.arange(len(imgs))
    # Learn filters
    filters = learn_cdl_filters(imgs, n_filters=args.n_filters, patch_size=args.patch, alpha=args.alpha, n_iter=args.iter)
    results = []
    for sigma in args.noise_levels:
        X_list, y_list = [], []
        for y, img in enumerate(imgs):
            for rep in range(args.repeats):
                noisy = add_gaussian_noise(img, sigma=sigma, seed=rep)
                X_list.append(noisy); y_list.append(y)
        X_imgs = X_list; y = np.array(y_list)
        X_train_imgs, X_test_imgs, y_train, y_test = train_test_split(X_imgs, y, test_size=0.3, random_state=42, stratify=y)
        t0 = time.time()
        X_train = build_features(X_train_imgs, filters, glcm_levels=args.glcm_levels)
        X_test  = build_features(X_test_imgs,  filters, glcm_levels=args.glcm_levels)
        acc, f1, _ = train_eval_classifier(X_train, y_train, X_test, y_test)
        dt = time.time() - t0
        print(f"Noise={sigma:.2f}  ACC={acc*100:.2f}%  F1={f1:.3f}  Time={dt:.2f}s")
        results.append({"Noise": sigma, "Accuracy": acc, "F1": f1, "TimeSec": dt})
    df = pd.DataFrame(results)
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_table: df.to_csv(out_dir / "metrics.csv", index=False)
    with open(out_dir / "results.md", "w") as f:
        f.write("# Results\n\n"); f.write(df.to_markdown(index=False))
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--texture_folder", type=str, default="data/textures")
    parser.add_argument("--output", type=str, default="data/results")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--n_filters", type=int, default=16)
    parser.add_argument("--patch", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--iter", type=int, default=200)
    parser.add_argument("--glcm_levels", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--noise_levels", type=float, nargs="+", default=[0.05,0.10,0.15,0.20,0.25])
    parser.add_argument("--save_table", action="store_true")
    args = parser.parse_args()
    main(args)