# IterComp on MetaX C500

IterComp is an SDXL text-to-image model trained to improve how images follow prompts about objects, attributes, and relationships. C500 uses the A100 checkpoint and sampler configuration with 512 × 512 output, 50 Euler steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. The adapter upcasts the VAE to FP32 during decoding, matching the A100 pipeline. [Published IterComp weights](https://huggingface.co/comin/IterComp/tree/f584ce55ec0b98fd07968ce3d1291f26d4f9f076)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned inference weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/itercomp/run.sh \
  --prompt 'a clock to the left of a vase' --seed 42 --output /outputs/scene.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.8250** on C500 and **0.8000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model itercomp
```
