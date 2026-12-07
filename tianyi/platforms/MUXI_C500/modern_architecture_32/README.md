# Modern Architecture 32 on MetaX C500

This unconditional DDPM generates 32 × 32 low-poly architecture images. Both launchers use the published U-Net, 20 DDPM steps and one seeded accelerator generator per image. They use FP32 with TF32 disabled for convolutions and matrix multiplications. [Published checkpoint](https://huggingface.co/benlehrburger/modern-architecture-32/tree/850a208a07c817d2ca29075caec648abf7914ea1)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/modern_architecture_32/run.sh --seed 42 --output-dir /outputs/architecture
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images with 166 photos resized to 32 × 32. Both platforms score on the CPU with batches of 8 and KID seed 0. The FP32 comparison gave FID 354.0227 on C500 and 354.0192 on A100. [Public reference data](https://huggingface.co/datasets/0xgr3y/arch-building-dataset/tree/649a1ae49e5859742fa10776ca8e34e62e0489b2)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model modern_architecture_32
```
