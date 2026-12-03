# AnimaYume v0.2

AnimaYume is an anime text-to-image model based on Anima. The launcher downloads the v0.2 diffusion model, Qwen text encoder, and VAE and uses the native ComfyUI loader and sampler on one A100 with CUDA 12.4. [Model and license](https://huggingface.co/duongve/AnimaYume/tree/b47fb651c5bc258e55795531a9d61daf90311f58)

```sh
bash tianyi/models/anima_yume/run.sh --prompt 'a train at a snowy station' --output /outputs/anima_yume/train.png
```

```sh
python3 evaluation/geneval/evaluate.py --model anima_yume
```

The archived A100 run scored **0.76875** on the first 100 GenEval prompts. It generated one 512 × 512 image per prompt using ER-SDE with the simple scheduler, 25 steps, guidance 4.0 and seeds 42–141. [GenEval protocol](../../../evaluation/geneval/README.md)
