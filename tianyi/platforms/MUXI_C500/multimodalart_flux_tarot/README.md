# FLUX Tarot v1 on MetaX C500

[Tarot v1](https://huggingface.co/multimodalart/flux-tarot-v1) is a LoRA for
illustrating tarot cards with [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The runner downloads the adapter from Hugging Face and the base model from
ModelScope. It uses BF16 with CPU offload.

## Generate a card

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. From the repository
root, run the following command.

```sh
bash tianyi/platforms/MUXI_C500/multimodalart_flux_tarot/run.sh \
  --prompt 'a lighthouse in the style of TOK a trtcrd tarot style' \
  --seed 42 --output /outputs/lighthouse.png
```

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_flux_tarot
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged. Each image uses the author's 768 × 1024 dimensions, 20 steps,
guidance 3.5 and a 256-token T5 limit. The launcher enables MACA's
A100-compatible random number generator for device seeds 42–141.
