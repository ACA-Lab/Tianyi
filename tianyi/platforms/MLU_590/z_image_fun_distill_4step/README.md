# Z-Image Fun Distill 4-Step on MLU590

The [Fun Distill LoRA](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill/tree/f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c)
lets the original [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021)
generate a 512 × 512 image in four steps. Both platforms load the 2603 adapter
at strength 0.8 and use the [same sampling settings](../../../models/z_image_fun_distill_4step/config.json).

## Inference

The first run downloads both checkpoints from Hugging Face. The CPU draws
the initial noise from the seed. The text encoder, transformer and VAE run
in BF16 on one MLU590 with guidance 1.

```bash
bash tianyi/platforms/MLU_590/z_image_fun_distill_4step/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with seeds 42–141. The score averages the accuracies for 80 single-object
and 20 two-object prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_fun_distill_4step
```

Results are saved in `outputs/z_image_fun_distill_4step/geneval100-mlu590/geneval_metrics.json`.
