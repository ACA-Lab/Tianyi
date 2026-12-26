# SD3.5 Chinese Line Art on MLU590

[Chinese Line Art](https://huggingface.co/Shakker-Labs/SD3.5-LoRA-Chinese-Line-Art/tree/c04b85614200adf1909b7f018527a86e41964fcc)
is a LoRA for line drawings with Stable Diffusion 3.5 Large. The [A100 configuration](../../../models/sd35_chinese_line_art/config.json)
selects the same BF16 base, adapter and negative prompt for both platforms.

## Inference

The [shared image](../../../../dockerfiles/README.md#mlu590-images) downloads
the base from ModelScope and the LoRA from Hugging Face. It moves each model
component to the MLU when needed. The adapter stays active at scale 1.0.

```sh
bash tianyi/platforms/MLU_590/sd35_chinese_line_art/run.sh \
  --prompt 'a boat on a river, mountains in the distance, Chinese line art' \
  --seed 42 --output /outputs/line-art.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts without
a style suffix. MLU590 generates 768 × 768 images with 24 FlowMatch Euler
steps and guidance 4.0. The initial noise uses Philox with seeds 42–141.
The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_chinese_line_art
```
