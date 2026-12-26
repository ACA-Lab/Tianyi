# Leonardo AI Style Illustration on MLU590

[Leonardo AI Style Illustration](https://huggingface.co/goofyai/Leonardo_Ai_Style_Illustration/blob/685526be6948e03ccf2c74c18504db467e22c0c3/README.md) adds a vector illustration style to SDXL.
The first run downloads SDXL 1.0 from ModelScope and the LoRA from Hugging Face.
The LoRA strength is 1, within the author’s recommended range of 0.7 to 1.
The [shared preset](../../../models/leonardo_ai_style_illustration_trigger/config.json) adds `leonardo style` to each prompt.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MLU_590/leonardo_ai_style_illustration_trigger/run.sh \
    --prompt 'a lighthouse beside a winding road' --seed 42 \
    --output /outputs/leonardo_ai_style_illustration_trigger/sample.png
```

The two text encoders and the U-Net run in FP16. The VAE decodes in FP32.
Both platforms use 512 × 512 images, 50 Euler steps, guidance 7.5 and the same
CPU generator for initial noise.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model leonardo_ai_style_illustration_trigger
```

The [GenEval subset](../../../../evaluation/geneval/README.md) contains 80 single-object
and 20 two-object prompts. The evaluator generates one image per prompt with
seeds 42–141 and averages the two category scores.
