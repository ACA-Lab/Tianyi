# Complex Lineart on MLU590

[Complex Lineart](https://huggingface.co/Conflictx/Complex-Lineart/tree/dde442f43c4a71c0d0c1ca943f2d26c7b721d445) is a Stable Diffusion model for detailed line drawings. The first run downloads the weights from Hugging Face and loads them in FP16. The MLU implementation rounds the convolution output before adding bias and stores GroupNorm statistics in FP16.

## Inference

Run from the repository root. The [shared configuration](../../../models/complex_lineart/config.json) uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/complex_lineart/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/complex_lineart/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model complex_lineart
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images using CPU seeds 42–141. The command runs the detector on MLU590. The archived comparison used the same A100 detector for both sets of images and scored **0.36875** for MLU590 and **0.37500** for A100.
