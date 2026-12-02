# AmbientMix

The archived A100 run loaded the released single-file checkpoint with the Stable Diffusion v1 configuration and a separate CLIP encoder and tokenizer. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a CUDA generator. [Model release](https://huggingface.co/OedoSoldier/ambientmix/tree/5d9b3c9b7e015133f37666e9ab516be16a3b3681) · [Generation settings](config.json)

```bash
bash tianyi/models/ambientmix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ambientmix/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 75 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ambientmix
```
