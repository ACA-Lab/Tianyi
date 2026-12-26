# RomixERR Z-Image-Turbo LoRA on MLU590

[RomixERR’s LoRA](https://huggingface.co/RomixERR/Pornmaster_v1-Z-Images-Turbo/tree/2da2579a717ecb4059963421b4f974a719f3cd64)
adapts Z-Image-Turbo for portrait photography. The runner downloads the BF16
base model and checkpoint `000044700` from Hugging Face. It keeps the adapter
unfused at scale 1.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The [A100 configuration](../../../models/romixerr_z_image_turbo_lora/config.json)
uses 16 steps and guidance 0 at 512 × 512. Each component moves to MLU590
for computation and returns to CPU memory when idle.

```bash
tianyi/platforms/MLU_590/romixerr_z_image_turbo_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without a trigger word and CPU seeds 42–141. The CPU detector scores the
single-object and two-object categories separately and averages their accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model romixerr_z_image_turbo_lora
```
