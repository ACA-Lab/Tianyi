# StudioGhibli.Redmond V2

Generate a single image on an A100.

```sh
bash tianyi/models/studio_ghibli_redmond_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/studio_ghibli_redmond_v2/bench.png
```

The run applied the LoRA at its default scale of 1.0 to SDXL Base 1.0 in FP16 on CUDA. It generated 512 × 512 images in 20 steps with guidance scale 5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2/tree/303da5a04027e0a1095fcf088bed56d2c0e7314f) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model studio_ghibli_redmond_v2
```

The archived results give 71/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.61875**. [GenEval protocol](../../../evaluation/geneval/README.md)
