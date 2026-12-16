# Stable Diffusion v1.4 on MLU590

This CompVis text-to-image checkpoint generates 512 × 512 images.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/stable_diffusion_v1_4/config.json) specify
20 PNDM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/CompVis/stable-diffusion-v1-4/tree/133a221b8aa7292a167afc5127cb63fb5005638b) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/stable_diffusion_v1_4/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_4/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_v1_4
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
MLU590 scored **0.65** and A100 scored **0.625**.
