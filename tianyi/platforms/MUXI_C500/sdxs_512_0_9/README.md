# SDXS 512 v0.9 on MetaX C500

SDXS 512 v0.9 is a one-step text-to-image model. C500 reuses the A100 pipeline with the original UNet, text encoder, and small autoencoder in FP32. Both platforms generate 512 × 512 images with one PNDM step, trailing timestep spacing, guidance scale 0, and a seeded GPU generator. [Published model](https://huggingface.co/IDKiro/sdxs-512-0.9/tree/c332f05f60eb4b453de513be52c2a18c48d8cfe6)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/sdxs_512_0_9/run.sh \
  --prompt 'a red fox standing in snow' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.61250** on C500 and **0.61875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxs_512_0_9
```
