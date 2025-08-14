# Fractal-Haralick + Convolutional Dictionary Learning (CDL) for Texture Detection

This repository implements the pipeline combining **Fractal (box-counting)** + **Haralick (GLCM)** features with a lightweight **CDL-like** feature extractor.

## 📊 Example Results

| Noise Level (σ) | Accuracy (%) | F1-score (macro) | Time (s) |
|-----------------|--------------|------------------|----------|
| 0.05            | 80.00        | 0.733            | 4.08     |
| 0.10            | 100.00       | 1.000            | 4.01     |
| 0.15            | 80.00        | 0.733            | 4.05     |
| 0.20            | 80.00        | 0.733            | 4.02     |
| 0.25            | 20.00        | 0.067            | 4.14     |

> These are from a quick demo run on 5 small built-in textures (brick, grass, gravel, camera, coins)  
> with 3 repeats per noise level and 16 learned filters.  
> Accuracy and F1 will vary with dataset size, filter count, and noise settings.

---

## 📄 Citation

If you use this repository in your work, please cite both the original paper and this implementation:

```bibtex
@article{AnsarJabbari2024,
  title   = {Convolutional Dictionary Learning with Fractal-Haralick for Texture Detection},
  author  = {Ansar, Zahra and Jabbari, Ali},
  Journal = {Journal of New Researches in Mathematics},
  year    = {2024},
  ISSN    = {2588-588X}
}

@misc{FractalHaralickCDL2025,
  title   = {Fractal-Haralick + CDL for Texture Detection},
  author  = {Ali Jabbari},
  year    = {2025},
  howpublished = {GitHub repository},
  url     = {https://github.com/AliJabbari2008/CDL-Fractal-Haralick}
}
```