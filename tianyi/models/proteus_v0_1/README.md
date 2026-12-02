# Proteus v0.1

Generate a single image on an A100.

```sh
bash tianyi/models/proteus_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_1/bench.png
```

The archived run generated 1024 × 1024 images in FP32 with 25 steps, guidance scale 7, a CUDA generator and the EulerAncestralDiscreteScheduler scheduler. The checkpoint loader uses the SDXL base configuration and text encoders. [Published model](https://huggingface.co/dataautogpt3/ProteusV0.1/tree/df03cdcf9710582988b9ceb2bde3059a3f5401a9) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_1
```

The archived results give 80/80 correct single-object prompts and 16/20 correct two-object prompts. The mean of the two category accuracies is **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)
