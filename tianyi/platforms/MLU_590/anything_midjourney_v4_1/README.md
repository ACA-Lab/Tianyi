# Anything Midjourney v4.1 on MLU590

[Anything Midjourney v4.1](https://huggingface.co/Joeythemonster/anything-midjourney-v-4-1/tree/30f10e5ddc00bd24fd939c0aee63f8ebf1be6a41)
is a DreamBooth fine-tune for stylized illustrations. The runner loads
the text encoder, denoiser and VAE bundled with this checkpoint.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16. The
[A100 configuration](../../../models/anything_midjourney_v4_1/config.json) sets a 512 × 512
output, 50 PNDM steps and guidance 7.5. Initial noise comes from the CPU generator.

```bash
bash tianyi/platforms/MLU_590/anything_midjourney_v4_1/run.sh \
    --prompt 'a small greenhouse in a snowy forest, illustrated book cover' \
    --seed 42 --output /outputs/greenhouse.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anything_midjourney_v4_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. The final score is the mean of the two accuracies.
