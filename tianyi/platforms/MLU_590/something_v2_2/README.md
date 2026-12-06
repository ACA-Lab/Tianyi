# SomethingV2.2 on MLU590

SomethingV2.2 is an anime-oriented Stable Diffusion merge for text-to-image generation. The MLU runner loads the published Diffusers components in FP16 and uses the repository’s PNDM scheduler. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/NoCrypt/SomethingV2_2/tree/e3f7b49fdc4d9d0320babb464c8b1deea8e39dde)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/something_v2_2/sample.png`.

```sh
bash tianyi/platforms/MLU_590/something_v2_2/run.sh \
  --prompt 'an illustration of a tram climbing a hill at dusk' --seed 42 --output /outputs/something_v2_2/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.75625**, with 77/80 and 11/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model something_v2_2
```

Images, detector results and `geneval_metrics.json` go to `outputs/something_v2_2/geneval100-mlu590/`.
