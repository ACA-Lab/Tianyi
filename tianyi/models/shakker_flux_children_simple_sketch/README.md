# Shakker FLUX Children Simple Sketch

Generate an image with the Children Simple Sketch LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Children-Simple-Sketch/tree/e71e7326cd798e27d3db3453c29f7428fc0318f2) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_children_simple_sketch/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_children_simple_sketch/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 79/80 single-object and 18/20 two-object images, yielding mean category accuracy **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_children_simple_sketch
```
