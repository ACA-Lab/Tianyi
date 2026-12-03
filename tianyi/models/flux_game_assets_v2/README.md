# FLUX Game Assets v2 LoRA

Apply the Game Assets v2 LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 512 × 512 pixels, 50 steps and a 512-token T5 limit. Guidance was 7.5 with a CPU generator. [Adapter](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2/tree/f7c4404eafa982c94ea4eb584556025b710d9050) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_game_assets_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_game_assets_v2/bench.png
```

GenEval accepted 78/80 single-object images and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.7875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_game_assets_v2
```
