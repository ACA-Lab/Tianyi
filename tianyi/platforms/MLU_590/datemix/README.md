# DateMix on MLU590

[DateMix](https://huggingface.co/Hemlok/DateMix/tree/99635b6d35ce4c7f502bd6964cbdc0b142cac33a)
is an illustration model based on Stable Diffusion 1.5. It uses the CLIP
encoder, U-Net and VAE bundled in `DateMix.safetensors`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the checkpoint from Hugging Face and the SD 1.5
configuration from ModelScope. The [A100 settings](../../../models/datemix/config.json)
use 50 DDIM steps, guidance 7 and an empty negative prompt. The author's
Clip skip 2 selects the penultimate CLIP layer (`clip_skip=1` in Diffusers).

```sh
bash tianyi/platforms/MLU_590/datemix/run.sh \
    --prompt 'an illustration of a mountain village' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model datemix
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141. The model generates 512 × 512 images in
FP16 on MLU590. The CPU detector scores 80 single-object and 20 two-object
prompts, giving both categories equal weight.
