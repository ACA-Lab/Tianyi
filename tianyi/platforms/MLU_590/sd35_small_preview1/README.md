# Stable Diffusion 3.5 Small Preview 1 on MLU590

[Stable Diffusion 3.5 Small Preview 1](https://huggingface.co/kpsss34/Stable-Diffusion-3.5-Small-Preview1)
is a text-to-image model with three text encoders. The image includes the
[author’s pipeline](https://github.com/kpsss34/ComfyUI-kpsss34/blob/3ad8381df077dfe24faaac8505a53a26dc34ee65/pipeline_stable_diffusion_3_S.py).
It runs in BF16 with 40 FlowMatch Euler steps, shift 3 and guidance 5 at 768 × 768.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the checkpoint from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/sd35_small_preview1/run.sh \
    --prompt 'a red canoe on a mountain lake' --seed 42 --output /outputs/sd35_small_preview1/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without a prefix. The CPU generator uses seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_small_preview1
```
