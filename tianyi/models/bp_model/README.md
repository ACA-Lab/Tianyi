# BPModel

Generate a single image on an A100.

```sh
bash tianyi/models/bp_model/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bp_model/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP32. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/Crosstyan/BPModel/tree/2894eb5f8eb98a4d3283806478de0c648ffb6c38) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model bp_model
```

The archived results give 68/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.525**. [GenEval protocol](../../../evaluation/geneval/README.md)
