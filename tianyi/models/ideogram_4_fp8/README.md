# Ideogram 4 FP8

The FP8 weights use FP16 compute. The run draws initial FP32 noise on the CPU and maps the Diffusers FlowMatch Euler sigmas onto the native sampler’s time grid. The published settings use 512 × 512 pixels, 50 steps and guidance 7.5 on one A100. Accept Ideogram’s model terms and set `HF_TOKEN` to download the weights. [Checkpoint](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) · [Inference code](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2)

```sh
bash tianyi/models/ideogram_4_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_fp8/bench.png
```

GenEval accepted 42/80 single-object and 6/20 two-object images, yielding **0.4125**. The evaluator uses the first 100 official prompts with seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ideogram_4_fp8
```
