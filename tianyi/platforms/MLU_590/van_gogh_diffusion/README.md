# Van Gogh Diffusion on MLU590

[Van Gogh Diffusion](https://huggingface.co/dallinmackay/Van-Gogh-diffusion/tree/b02f2d853812d352e9d9023c2aae091878f1ee1e) generates painterly images from text. The first run downloads the model from Hugging Face and loads it in FP16. Both platforms use the [same settings](../../../models/van_gogh_diffusion/config.json) for 512 × 512 images, 25 PNDM steps and guidance 7.5.

## Inference

Run from the repository root with the shared MLU590 image. The [shared cache](../chronoedit_14b/README.md#inference) supplies the initial noise tables and the 160 frequencies used by the UNet time embedding. If your cache predates `freq320.f32`, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy the updated directory to the MLU host.

```sh
bash tianyi/platforms/MLU_590/van_gogh_diffusion/run.sh \
    --prompt 'a fishing village in the style of Van Gogh' --seed 42 --output /outputs/van_gogh_diffusion/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model van_gogh_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector scored **0.5625** on MLU590 images and **0.5875** on A100 images.
