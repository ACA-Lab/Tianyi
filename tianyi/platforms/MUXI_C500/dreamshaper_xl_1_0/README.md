# DreamShaper XL 1.0 on MetaX C500

DreamShaper XL 1.0 is an SDXL checkpoint for generating illustrations and photographic images. The C500 launcher reuses the A100 pipeline with the published checkpoint and DEIS scheduler. Both platforms load FP16 weights and generate 512 × 512 images with 50 steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Lykon/dreamshaper-xl-1-0/tree/41e6644752a8c9aa63930e6043c4fd83c7708420)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_xl_1_0/run.sh \
  --prompt 'an illustration of a stone bridge in an autumn forest' \
  --seed 42 --output /outputs/bridge.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.53125** on C500 and **0.54375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_1_0
```
