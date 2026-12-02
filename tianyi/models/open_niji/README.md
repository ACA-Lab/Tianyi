# OpenNiji

The archived A100 run loaded the released Diffusers checkpoint in FP16. It generated 512 × 512 images with 20 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CUDA generator. [Model release](https://huggingface.co/ShoukanLabs/OpenNiji/tree/21c401a0b83a4ad6dbb1fd228feccca7bc66a0a2) · [Generation settings](config.json)

```bash
bash tianyi/models/open_niji/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/open_niji/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.73125**, with 77 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model open_niji
```
