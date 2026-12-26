# Shakker FLUX Live 3D on MLU590

[Live 3D](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-live-3D/tree/5f487d6ff68d6b94ff41a90ff5c6ab7fd5c4a66b) is a FLUX.1-dev LoRA that turns a prompt into a stylized 3D scene. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The launcher fuses the adapter at scale 1.1. No trigger word is needed.

```sh
bash tianyi/platforms/MLU_590/shakker_flux_live_3d/run.sh \
    --prompt 'a plush purple monkey on a city bus' --seed 42 --output /outputs/live_3d.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](../../../models/shakker_flux_live_3d/config.json) for BF16 inference at 1024 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_live_3d
```
