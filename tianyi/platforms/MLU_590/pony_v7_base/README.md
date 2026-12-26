# Pony V7 Base on MLU590

[Pony V7 Base](https://huggingface.co/purplesmartai/pony-v7-base) generates 1024 × 1024 images from text. The [A100 workflow](../../../models/pony_v7_base/workflow.json) pairs the Pony checkpoint with a separate Qwen Image text encoder and VAE. It pads the prompt to 768 tokens and uses 50 Euler steps with the simple schedule and guidance 3.5.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads all three files from Hugging Face. The weights are subject to the [Pony License](https://huggingface.co/purplesmartai/pony-v7-base/blob/af688af595b3ed4d482e2997a0804250a06a9e8f/LICENSE).

```sh
bash tianyi/platforms/MLU_590/pony_v7_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pony_v7_base
```

The [GenEval evaluator](../../../../evaluation/geneval/README.md) runs the first 100 prompts with seeds 42–141. It reports the mean of the single-object and two-object accuracies.
