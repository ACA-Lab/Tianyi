# Anything v3.0 on MetaX C500

Anything v3.0 is a Stable Diffusion checkpoint trained to generate anime-style art. Both platforms use the same FP16 weights and generate 512 × 512 images with 20 PNDM steps, guidance 7.5, and a seeded CUDA generator. C500 uses MACA's compatible random generation and computes VAE decoder group normalization in FP32, returning the result as FP16. [Published checkpoint](https://huggingface.co/admruul/anything-v3.0/tree/6ee5f26c14519bfe3d75e42694ed9e777b7ad7e1)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anything_v3/run.sh \
  --prompt 'an anime illustration of a train at dusk' --seed 42 --output /outputs/train.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.59375** on C500 and **0.60625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3
```
