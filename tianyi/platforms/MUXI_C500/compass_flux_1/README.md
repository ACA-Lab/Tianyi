# CoMPaSS FLUX.1 on MetaX C500

[CoMPaSS FLUX.1](https://huggingface.co/blurgy/CoMPaSS-FLUX.1) is a FLUX.1-dev LoRA for spatial relationships in text prompts. The pipeline uses BF16, model CPU offload and the default adapter scale of 1.0.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 configuration](../../../models/compass_flux_1/config.json) uses 20 steps, guidance 3.5 and a maximum sequence length of 256 for a 512 × 512 image.

```sh
bash tianyi/platforms/MUXI_C500/compass_flux_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on C500 with device seeds 42–141. This subset covers object presence only. Spatial relationships require prompts from the full benchmark.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model compass_flux_1
```
