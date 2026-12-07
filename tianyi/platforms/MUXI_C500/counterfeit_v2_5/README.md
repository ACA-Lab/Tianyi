# Counterfeit V2.5 on MetaX C500

Counterfeit V2.5 is a Stable Diffusion checkpoint for generating anime-style images. The C500 launcher reuses the A100 pipeline with FP16 weights, 512 × 512 output, 20 DDIM steps, guidance 7.5, and an empty negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/gsdf/Counterfeit-V2.5/tree/93c5412baf37cbfa23a3278f7b33b0328db581fb)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/counterfeit_v2_5/run.sh \
  --prompt 'an anime illustration of a train station at dusk' \
  --seed 42 --output /outputs/station.png
```

## Evaluation

Mean category accuracy was **0.61250** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v2_5
```
