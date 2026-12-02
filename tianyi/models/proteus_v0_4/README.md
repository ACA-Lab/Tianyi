# Proteus v0.4

Generate a prompt on one A100.

```sh
bash tianyi/models/proteus_v0_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_4/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used KDPM2AncestralDiscreteScheduler, 20 steps, guidance 4 and a CUDA random generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.4/tree/0dfa4101db540e7a4b2b6ba6f87d8d7219e84513) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_4
```

The archived detector recorded 80/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
