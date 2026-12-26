# Graphic Novel Illustration on MLU590

[Graphic Novel Illustration](https://huggingface.co/blink7630/graphic-novel-illustration/blob/1b7b5299e288d4b5984b7244a033b0649b01541a/README.md) draws comic panels with ink outlines and flat colors. The first run downloads SDXL 1.0 from ModelScope and the LoRA from Hugging Face.
The author uses the adapter at full strength. The [shared preset](../../../models/graphic_novel_illustration_trigger/config.json) adds `graphic novel illustration` to each prompt.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MLU_590/graphic_novel_illustration_trigger/run.sh --prompt 'a train crossing a mountain bridge' --seed 42 --output /outputs/graphic_novel_illustration_trigger/sample.png
```

Both platforms use FP16, 512 × 512 images, 20 Euler steps and guidance 5. The initial noise comes from a CPU generator.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model graphic_novel_illustration_trigger
```

The [GenEval subset](../../../../evaluation/geneval/README.md) contains 80 single-object and 20 two-object prompts. The evaluator generates one image per prompt with seeds 42–141 and averages the two category scores.
