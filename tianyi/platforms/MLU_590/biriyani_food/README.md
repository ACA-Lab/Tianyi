# Biriyani Food on MLU590

[Biriyani Food](https://huggingface.co/ashiqabdulkhader/biriyani-food/tree/79319db1bbfed93b5c5f90dc4c2f245d46bfcdff)
is a DreamBooth model trained on photographs of biriyani.
The author uses the phrase `a photo of biriyani food` in the prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/biriyani_food/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/biriyani_food/run.sh \
    --prompt 'a photo of biriyani food served in a brass bowl on a wooden table' \
    --seed 42 --output /outputs/biriyani.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model biriyani_food
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
