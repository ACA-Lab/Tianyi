# Norweigen Fjords

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/StatsGary/norweigen-fjords-fjords/tree/c96149737874fafe32214788a63284c094c05048) · [Generation settings](config.json)

```bash
bash tianyi/models/norweigen_fjords/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/norweigen_fjords/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.60625**, with 77 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model norweigen_fjords
```
