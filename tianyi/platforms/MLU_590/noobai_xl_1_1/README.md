# NoobAI XL 1.1 on MLU590

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1/tree/814a274af2b8097c0828819d561ec74c7d0c6cea)
is an SDXL checkpoint for anime illustrations. The MLU590 runner shares the
[A100 configuration](../../../models/noobai_xl_1_1/config.json) and loads the
Diffusers components in FP16 from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. The example generates a 512 × 512 image
in 50 Euler steps with guidance 7.5. The initial noise uses a CPU generator.

```bash
tianyi/platforms/MLU_590/noobai_xl_1_1/run.sh \
    --prompt 'a hilltop observatory under a starry sky' \
    --seed 42 --output /outputs/observatory.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores the 80 single-object and 20
two-object prompts separately. The reported score averages the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model noobai_xl_1_1
```
