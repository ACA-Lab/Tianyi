# NCSN++ LSUN Bedroom on MetaX C500

Google's NCSN++ model generates 256 × 256 bedroom images. Both platforms use the published FP32 checkpoint, 2,000 Score SDE VE steps, and one seeded CPU generator per image. [Published checkpoint](https://huggingface.co/google/ncsnpp-bedroom-256/tree/c62041310b619c4fd85b78865f91ceca135c3993)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ncsnpp_bedroom/run.sh --seed 42 --output-dir /outputs/ncsnpp_bedroom
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images from seeds 42–141 with 300 LSUN bedroom validation JPEGs. Both platforms score on the CPU with batches of 8 and KID seed 42. The archived KID was 0.009933 on C500 and 0.009701 on A100. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_bedroom
```
