# Shakker AWPortrait-FL

The formal run used the full Diffusers checkpoint, including its three transformer shards. It placed the FP16 text encoders and denoiser on a single A100 and upcast the FP16 VAE to FP32 for decoding. It generated 1024 × 1024 images at 28 steps and guidance 3.5 with a CPU generator and a 512-token T5 limit. [Model](https://huggingface.co/Shakker-Labs/AWPortrait-FL/tree/4a561ed1f5be431d8080913ec7f3e0e989da3bcd) · [Configuration](config.json)

```sh
bash tianyi/models/shakker_awportrait_fl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_awportrait_fl/bench.png
```

GenEval accepted 77/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.90625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_awportrait_fl
```
