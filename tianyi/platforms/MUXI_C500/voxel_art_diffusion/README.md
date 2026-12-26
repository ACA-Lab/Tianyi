# Voxel Art Diffusion on MetaX C500

Voxel Art Diffusion is a Stable Diffusion model for generating illustrations with a block-built voxel style. The C500 launcher reuses the A100 model loader and sampling settings. Both platforms generate 512 × 512 images from the published FP16 model with 25 PNDM steps, guidance 7.5, and a seeded GPU generator. The C500 UNet uses FP32 accumulation for the convolutions covered by its precision evaluation. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_VoxelArt_Model/tree/47f35015959bdb77e6057125c577cbdaae60c87c)

## Inference

Build the shared C500 image and select a render node. The launcher fetches the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/voxel_art_diffusion/run.sh \
  --prompt 'a voxel art illustration of a lighthouse' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.61250** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxel_art_diffusion
```
