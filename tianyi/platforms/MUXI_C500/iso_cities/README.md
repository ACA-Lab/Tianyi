# isoCities on MetaX C500

isoCities is a Stable Diffusion checkpoint fine-tuned for isometric city scenes. The C500 launcher shares the A100 inference entry point. Both platforms use FP16 weights, 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Astroboy/isoCities/tree/f8ad7c4fc44acce2e1385924db3d7f5a5a2ca5b7)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers files from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/iso_cities/run.sh \
  --prompt 'an isometric city' --seed 42 --output /outputs/isometric-city.png
```

## Evaluation

GenEval mean category accuracy on the same 100 prompts was **0.61875** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iso_cities
```
