# SD3.5 Linear Red Light

Load the author’s LoRA into the BF16 Stable Diffusion 3.5 Large pipeline with model CPU offload on one A100. The GenEval run used the original 100 prompts, 768 × 768 pixels, 24 steps, CFG 4 and a CUDA generator. The reference negative prompt is in the configuration. [Adapter](https://huggingface.co/Shakker-Labs/SD3.5-LoRA-Linear-Red-Light/tree/5cacdb5abf2413af10d7cc3fe4de0c904faa2286) · [Configuration](config.json)

```sh
bash tianyi/models/sd35_linear_red_light/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_linear_red_light/bench.png
```

GenEval accepted 79/80 single-object images and 15/20 two-object images. Mean category accuracy was **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sd35_linear_red_light
```
