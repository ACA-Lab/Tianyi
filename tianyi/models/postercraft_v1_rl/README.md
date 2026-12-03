# PosterCraft v1 RL

Generate posters with the BF16 PosterCraft transformer on FLUX.1-dev. The author’s Qwen3-8B agent rewrites each incoming prompt before FLUX generates the image. The A100 run used 832 × 1216, 28 steps, guidance 3.5 and model CPU offload. The request seed controls FLUX noise. Qwen samples its rewrite independently, so newly generated descriptions can differ. [Checkpoint](https://huggingface.co/PosterCraft/PosterCraft-v1_RL/tree/236201596c059a90c7396ef6dfac4ae81b2db0ac) · [Configuration](config.json)

The launcher downloads the author’s prompt rewriter and original non-commercial license into the model cache alongside the pinned model assets. [Author source](https://github.com/Ephemeral182/PosterCraft/blob/27ebc27b53100cec8889a223d8b03c2448540d39/inference_offload.py) · [License](https://github.com/Ephemeral182/PosterCraft/blob/27ebc27b53100cec8889a223d8b03c2448540d39/LICENSE)

```sh
bash tianyi/models/postercraft_v1_rl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/postercraft_v1_rl/bench.png
```

GenEval accepted 78/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.9125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model postercraft_v1_rl
```
