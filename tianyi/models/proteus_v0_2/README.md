# Proteus v0.2

Generate a prompt on one A100.

```sh
bash tianyi/models/proteus_v0_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_2/bench.png
```

The author’s Diffusers recipe uses an FP16 SDXL checkpoint and a [separate FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd). It uses KDPM2AncestralDiscreteScheduler, 50 steps, guidance 7.5, the author’s negative prompt and a CUDA random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.2/tree/4437fb7de964a3b4f323aaa73d1c4c73d064b0cb) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_2
```

The aligned GenEval run recorded 80/80 for single objects and 17/20 for two objects. The mean category accuracy is **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)
