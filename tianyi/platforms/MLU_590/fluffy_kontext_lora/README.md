# Fluffy Kontext LoRA on MLU590

[Fluffy](https://huggingface.co/drbaph/Fluffy-kontext-LoRA) gives objects in a reference image a soft, furry texture. The [A100 workflow](../../../models/fluffy_kontext_lora/workflow.json) scales the image to one megapixel and runs 25 Euler steps with the simple schedule, Flux guidance 2.5 and CFG 1.

## Inference

Set `HF_TOKEN` for an account with access to [FLUX.1 Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev). The launcher downloads the [pinned weights](../../../models/fluffy_kontext_lora/config.json) from Hugging Face. The MLU uses BF16 for the denoiser and VAE. ComfyUI stores the denoiser weights in FP8 and uses the A100 rounding sequence when applying the LoRA.

The workflow adds `make this object fluffy` before your instruction.

Example input · [avatar.png](../../../models/fluffy_kontext_lora/avatar.png)

```sh
bash tianyi/platforms/MLU_590/fluffy_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fluffy_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --output outputs/fluffy.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) prepares 50 edits with seeds 42 through 91. The Judge scores each result against the source image and the original instruction.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model fluffy_kontext_lora
```
