# Hitokomoru Diffusion on MLU590

[Hitokomoru Diffusion](https://huggingface.co/Linaqruf/hitokomoru-diffusion/tree/5a70775f860952982d3353961c3e7b1ad84cc9c1)
is a Stable Diffusion fine-tune for anime illustrations. The MLU590 runner
uses the [A100 configuration](../../../models/hitokomoru_diffusion/config.json)
with 50 DDIM steps, guidance 7.5 and a 512 × 512 canvas.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner fetches the checkpoint from Hugging Face. The text encoder,
U-Net and VAE run in FP16 on MLU590.

```bash
tianyi/platforms/MLU_590/hitokomoru_diffusion/run.sh \
    --prompt 'a cyclist under cherry blossoms, soft afternoon light' \
    --seed 42 --output /outputs/cyclist.png
```

## Evaluation

The [GenEval](../../../../evaluation/geneval/README.md) runner pairs the
first 100 prompts with CPU seeds 42–141. It scores the images on CPU and
reports the mean of the single-object and two-object accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hitokomoru_diffusion
```
