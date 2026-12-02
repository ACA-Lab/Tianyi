# Half Illustration

Generate a single image on an A100.

```sh
bash tianyi/models/half_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/half_illustration/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/davisbro/half_illustration/tree/34294fde98023082a2fe973ec2232ae776be85dd) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model half_illustration
```

The archived results give 77/80 correct single-object prompts and 16/20 correct two-object prompts. The mean of the two category accuracies is **0.88125**. [GenEval protocol](../../../evaluation/geneval/README.md)
