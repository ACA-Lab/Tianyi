# EimisSemiRealistic v1.0

Generate a semi-realistic illustration on one NVIDIA A100. The runner downloads the author's Stable Diffusion 1.5 checkpoint and uses the separately pinned CLIP text encoder and tokenizer. Inference uses FP16, 512 × 512 images, a CUDA seed generator and 20 PNDM steps with guidance scale 7.5. [Model release](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a) · [Component revisions](config.json)

```bash
bash tianyi/models/eimis_semi_realistic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/eimis_semi_realistic/bench.png
```

Run all 100 prompts in the archived GenEval protocol. The official evaluator found the requested objects in 77 of 80 single-object prompts and 8 of 20 two-object prompts. The mean of the two category accuracies was **0.68125**. [GenEval dataset and evaluation procedure](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model eimis_semi_realistic
```
