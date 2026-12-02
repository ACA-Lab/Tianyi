# Proteus v0.2

Generate a prompt on one A100.

```sh
bash tianyi/models/proteus_v0_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_2/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used KDPM2AncestralDiscreteScheduler, 50 steps, guidance 7.5 and a CUDA random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.2/tree/4437fb7de964a3b4f323aaa73d1c4c73d064b0cb) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_2
```

The archived detector recorded 80/80 for single objects and 17/20 for two objects. The mean category accuracy is **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)
