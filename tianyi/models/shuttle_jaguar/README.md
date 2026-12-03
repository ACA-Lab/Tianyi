# Shuttle Jaguar

The denoiser and FP32 VAE ran on GPU 0. CLIP ran on GPU 1 and T5 on GPU 2. The archived run enabled VAE tiling and slicing. It generated 512 × 512 images at 50 steps and guidance 7.5 with a CPU generator and a 512-token T5 limit. [Model](https://huggingface.co/shuttleai/shuttle-jaguar/tree/33e7e758b248720802c1b479a2931e525a3eb3f5) · [Configuration](config.json)

```sh
bash tianyi/models/shuttle_jaguar/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_jaguar/bench.png
```

GenEval accepted 75/80 single-object images and 13/20 two-object images across 100 prompts. Mean category accuracy was **0.79375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shuttle_jaguar
```
