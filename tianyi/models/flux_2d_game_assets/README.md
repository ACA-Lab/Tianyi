# FLUX 2D Game Assets LoRA

Apply the 2D Game Assets LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 512 × 512 pixels, 50 steps and a 512-token T5 limit. Guidance was 7.5 with a CPU generator. [Adapter](https://huggingface.co/gokaygokay/Flux-2D-Game-Assets-LoRA/tree/61c3e47e0568abae216f7c16d511473aced59489) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_2d_game_assets/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_2d_game_assets/bench.png
```

GenEval accepted 69/80 single-object images and 6/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.58125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_2d_game_assets
```
