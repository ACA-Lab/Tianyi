# Frosting Lane FLUX on MetaX C500

[Frosting Lane FLUX](https://huggingface.co/alvdansen/frosting_lane_flux) is a FLUX.1-dev LoRA that adapts the Frosting Lane Redux illustration style for text-to-image generation. The pipeline uses BF16, model CPU offload and the default adapter scale of 1.0.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/frosting_lane_flux/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/frosting_lane_flux/config.json) uses 20 FlowMatch Euler steps, guidance 3.5 and a maximum sequence length of 256. Each prompt produces one 512 × 512 image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts with seeds 42–141. C500 scored **0.80000** and A100 scored **0.83750**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model frosting_lane_flux
```
