# FLUX President Yoon LoRA on MetaX C500

[FLUX President Yoon LoRA](https://huggingface.co/openfree/korea-president-yoon) adapts FLUX.1-dev for portraits of Yoon Suk Yeol. It uses the BF16 base model with CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 configuration](../../../models/openfree_flux_president_yoon/config.json) generates one 512 × 512 image per prompt with 20 steps, guidance 3.5 and a maximum sequence length of 256.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_president_yoon/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts with device seeds 42–141. The detector runs on C500 and uses the PyTorch implementation of multi-scale deformable attention.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_yoon
```
