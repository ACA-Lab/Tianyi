# AniFlatMix v2

The archived A100 run loaded the released single-file checkpoint with the Stable Diffusion v1 configuration and a separate CLIP encoder and tokenizer. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a CUDA generator. [Model release](https://huggingface.co/OedoSoldier/aniflatmix/tree/5ed6e29c8b9c4fe5a22fba4589ba11209b304a0d) · [Generation settings](config.json)

```bash
bash tianyi/models/aniflatmix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aniflatmix_v2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.525**, with 68 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model aniflatmix_v2
```
