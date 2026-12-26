# HugGAN StyleGAN Anime Faces on MLU590

The GenForce StyleGAN generator produces 512×512 anime faces. It uses the same HugGAN FP32 checkpoint, truncation of 0.7 over eight layers, and fixed synthesis noise as A100. [Checkpoint](https://huggingface.co/huggan/stylegan_animeface512/tree/a32c3431e70a95ac172f8081449b5a7d53b19c14)

## Inference

With the shared MLU590 image, run from the repository root to generate one face with seed 42.

```sh
bash tianyi/platforms/MLU_590/huggan_stylegan_animeface512/run.sh --seed 42 --output-dir /outputs/huggan_stylegan_animeface512
```

## Evaluation

The evaluator compares 100 generated faces with the same 100 AniGAN testA images used for the A100 result. The archived MLU590 run recorded **FID 270.9467** and **KID 0.257012 ± 0.005848**. [Dataset and scoring](../../../../evaluation/anigan_test/README.md)

```sh
python3 evaluation/anigan_test/evaluate_MLU590.py --model huggan_stylegan_animeface512
```
