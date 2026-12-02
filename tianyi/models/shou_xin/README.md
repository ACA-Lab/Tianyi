# Shou Xin

The publisher requires Hugging Face access approval. Accept the model terms and run `hf auth login` on the host. The launcher mounts the same Hugging Face cache in the container. [Model access](https://huggingface.co/Datou1111/shou_xin)

Generate a single image on an A100.

```sh
bash tianyi/models/shou_xin/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shou_xin/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/Datou1111/shou_xin/tree/5b6bd7c1f0f3dc4beb60cacf2068c4cdb7ed6310) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model shou_xin
```

The archived results give 79/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.84375**. [GenEval protocol](../../../evaluation/geneval/README.md)
