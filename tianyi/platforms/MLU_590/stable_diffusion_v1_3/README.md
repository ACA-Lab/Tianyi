# Stable Diffusion v1.3 on MLU590

CompVis Stable Diffusion v1.3 generates 512 × 512 images from text.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/stable_diffusion_v1_3/config.json) specify
25 PNDM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/CompVis/stable-diffusion-v1-3/tree/159f26fccae6e3ea26c797ad24c5e7033da5b1ee) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/stable_diffusion_v1_3/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_3/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_v1_3
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
Both platforms scored **0.59375**.
