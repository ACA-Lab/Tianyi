# Nail Set Diffuser on MLU590

[Nail Set Diffuser](https://huggingface.co/ringhyacinth/nail-set-diffuser/tree/a57d1ec102623f73f915af1e858ac01b2bc9e071)
is a Stable Diffusion fine-tune for nail designs. Include `Nail Set`
and describe the colors and pattern you want.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/nail_set_diffuser/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/nail_set_diffuser/run.sh \
    --prompt 'Nail Set, blue and white porcelain patterns, product photograph' \
    --seed 42 --output /outputs/porcelain.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nail_set_diffuser
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
