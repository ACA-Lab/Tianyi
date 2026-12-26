# SDXS-1B on MLU590

[SDXS-1B](https://huggingface.co/AiArtLab/sdxs-1b/tree/8620c1fa44f0e539be67edecbe7802edf84a1105) is AiArtLab’s text-to-image model. The first run downloads the weights and custom Diffusers pipeline from the pinned Hugging Face revision. See the [model license](https://huggingface.co/AiArtLab/sdxs-1b/blob/8620c1fa44f0e539be67edecbe7802edf84a1105/LICENSE) for usage terms.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The [A100 settings](../../../models/sdxs_1b/config.json) use FP16, 40 FlowMatch Euler steps, guidance 5 and a fixed negative prompt at 1024 × 1408. The MLU pipeline rounds the GroupNorm statistics in the UNet and VAE to FP16.

```sh
bash tianyi/platforms/MLU_590/sdxs_1b/run.sh \
    --prompt 'a tall glass greenhouse in the snow' --seed 42 --output /outputs/sdxs_1b/greenhouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxs_1b
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector scored **0.51875** on MLU590 images and **0.54375** on A100 images.
