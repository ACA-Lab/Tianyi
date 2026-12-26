# Naruto Diffusion on MLU590

[Naruto Diffusion](https://huggingface.co/lambda/sd-naruto-diffusers/tree/f78b56ea261be610c89058a59a3aa32dd29daac5)
is a Stable Diffusion checkpoint fine-tuned by Lambda Labs on anime
frames. The example uses a landscape prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16. The
[A100 configuration](../../../models/sd_naruto/config.json) sets a 512 × 512
output, 50 PNDM steps and guidance 7.5. Initial noise comes from the CPU generator.

```bash
bash tianyi/platforms/MLU_590/sd_naruto/run.sh \
    --prompt 'a hidden village above a waterfall, sunset, wide shot' \
    --seed 42 --output /outputs/waterfall.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_naruto
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. The final score is the mean of the two accuracies.
