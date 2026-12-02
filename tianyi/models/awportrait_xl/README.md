# AWPortrait XL v1.1

Generate a single image on an A100.

```sh
bash tianyi/models/awportrait_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/awportrait_xl/bench.png
```

The archived run loaded the single-file checkpoint in FP16 and upcast its VAE to FP32 for decoding. It generated 512 × 512 images with a CPU random generator, PNDM sampling, 50 steps and guidance scale 7.5. [Published checkpoint](https://huggingface.co/awplanet/AWPortraitXL/tree/48bef88a7bfa7d318747f5194b8296128e864aef) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model awportrait_xl
```

The archived results give 80/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
