# AWPortrait-QW on MLU590

[AWPortrait-QW](https://huggingface.co/Shakker-Labs/AWPortrait-QW) is a portrait LoRA for [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image). The [shared loader](../../../models/shakker_awportrait_qw/infer.py) sets the LoRA weight to 1, the image size to 1328 × 1328 and true CFG to 4 for 30 denoising steps.

## Inference

The runner downloads the pinned base and adapter from Hugging Face. The BF16 components stay on one MLU590. The CPU prepares the rotary frequencies and the MLU applies them during attention.

```sh
bash tianyi/platforms/MLU_590/shakker_awportrait_qw/run.sh \
  --prompt "a portrait of a violinist by a window" --seed 42 --output /outputs/portrait.png
```

## Evaluation

Run the first 100 [GenEval](../../../../evaluation/geneval/README.md) prompts with seeds 42–141. The CPU detector scores 80 single-object images and 20 object pairs. The final score averages the two category accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_qw
```
