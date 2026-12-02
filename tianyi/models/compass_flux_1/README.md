# CoMPaSS FLUX.1

Generate a single image on an A100.

```sh
bash tianyi/models/compass_flux_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/compass_flux_1/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/blurgy/CoMPaSS-FLUX.1/tree/c1a3627b0282268403caf00011a2401828f514a7) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model compass_flux_1
```

The archived results give 77/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.83125**. These 100 prompts contain no spatial-position category, so the score measures object presence only. [GenEval protocol](../../../evaluation/geneval/README.md)
