# Krea 2 Raw on MLU590

Krea 2 Raw is the base text-to-image checkpoint in the Krea 2 family. The Diffusers pipeline uses a Qwen3-VL text encoder and FlowMatch Euler sampling. On one MLU590 it runs the transformer and encoder in FP16, with FP32 VAE decoding. [Weights](https://huggingface.co/krea/Krea-2-Raw/tree/6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603)

## Inference

The shared MLU590 image downloads the pinned Diffusers checkpoint on first use. This command generates a 512 × 512 PNG in 50 steps with guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/krea_2_raw/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_raw/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.9625**, with 78/80 single-object and 19/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_raw
```
