# JWST Deep Space Diffusion on MetaX C500

JWST Deep Space Diffusion is a Stable Diffusion checkpoint trained on images from the James Webb Space Telescope. C500 uses the A100 inference entry point with the same FP16 weights, 512 × 512 output, 50 PNDM steps, guidance 7.5, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/dallinmackay/JWST-Deep-Space-diffusion/tree/774475adc0d65536f83d3e268371f02e2880c431)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/jwst_deep_space_diffusion/run.sh \
  --prompt 'a deep-space photograph of a spiral galaxy' --seed 42 \
  --output /outputs/galaxy.png
```

## Evaluation

Both platforms scored **0.69375** mean category accuracy on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jwst_deep_space_diffusion
```
