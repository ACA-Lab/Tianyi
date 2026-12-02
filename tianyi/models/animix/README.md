# AniMix

The archived A100 run loaded the released single-file checkpoint with the Stable Diffusion v1 configuration and a separate CLIP encoder and tokenizer. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a CUDA generator. [Model release](https://huggingface.co/OedoSoldier/animix/tree/f6ced700cf89d8f1e61906b6c10089a0985ac9c4) · [Generation settings](config.json)

```bash
bash tianyi/models/animix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animix/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7375**, with 78 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model animix
```
