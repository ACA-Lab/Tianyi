# MistoLine FLUX.dev

Generate an image from a caption and a reference photo. PiDiNet extracts a white outline on black at resolution 1024. The publisher’s Misto ControlNet node resizes the short side to 768 and crops both dimensions to multiples of 16. The sampler uses 20 steps, guidance 3.5, control strength 0.5 and an empty negative prompt. [Checkpoint](https://huggingface.co/TheMistoAI/MistoLine_Flux.dev/tree/3baeab6e6dca1be3eec699184cbb5be2efd4bad4) · [Workflow](workflow.json)

Accept the FLUX.1-dev license and supply `HF_TOKEN` for the gated base. The launcher downloads the Misto nodes and their license notice from the publisher at the pinned revision. The nodes and base model follow the FLUX.1-dev non-commercial license. [Base and license](https://huggingface.co/black-forest-labs/FLUX.1-dev) · [Misto nodes and terms](https://github.com/TheMistoAI/MistoControlNet-Flux-dev/tree/12931880cf5b9171b85e67eb194181f8baee770b#license)

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/mistoline_flux_dev/run.sh --image /workspace/tianyi/models/mistoline_flux_dev/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/mistoline_flux_dev/bench.png
```

The conditioned GenEval run used 93 COCO photos and seven two-object composites. It used filtered PiDiNet edges throughout. The publisher recommends Anyline for general use. Four A100 workers generated independent batches, with one GPU per sample. After an interruption the saved output at position 8 was recovered from ComfyUI. The evaluator accepted 32/80 single-object images and 2/20 two-object images. Mean category accuracy was **0.25**. [Reference mapping](../../../evaluation/geneval/coco_val2014.jsonl) · [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model mistoline_flux_dev
```
