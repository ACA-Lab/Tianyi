# FLUX Rolls-Royce LoRA on MetaX C500

This LoRA fine-tunes FLUX.1-dev to generate images of Rolls-Royce cars. Both platforms run in BF16 with model CPU offload and use 28 Flow Match Euler steps, guidance 3.5 and a 512-token limit at 1024 × 1024. The C500 launcher enables MetaX's A100-compatible GPU random number mode. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Rolls-Royce adapter](https://huggingface.co/seawolf2357/flux-lora-car-rolls-royce/tree/d4b6281e28ce0655482d488b273ee513c1dcae8f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the model and adapter on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_rolls_royce_lora/run.sh \
  --prompt 'A silver Rolls-Royce on a tree-lined road' --seed 42 --output /outputs/flux_rolls_royce_lora/car.png
```

The 100-prompt [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.9250 on C500 and 0.94375 on A100 in the archived acceptance run.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_rolls_royce_lora
```
