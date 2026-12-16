# OpenNiji on MLU590

[OpenNiji](https://huggingface.co/ShoukanLabs/OpenNiji/tree/21c401a0b83a4ad6dbb1fd228feccca7bc66a0a2) is a Stable Diffusion model for illustrations. The [A100 settings](../../../models/open_niji/config.json) use 20 PNDM steps, guidance 7.5 and an empty negative prompt at 512 × 512.

## Inference

Run from the repository root in the shared MLU590 image. The first run downloads the 13 pipeline files from Hugging Face. The model runs in FP16 on one MLU and uses the [shared A100 tables](../chronoedit_14b/README.md#inference) for initial noise.

```sh
bash tianyi/platforms/MLU_590/open_niji/run.sh \
    --prompt 'a garden after the rain' --seed 42 --output /outputs/open_niji/garden.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU detector scored **0.70000** on MLU590 images and **0.73125** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model open_niji
```
