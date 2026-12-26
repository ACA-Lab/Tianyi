# NCSN++ LSUN Church on MetaX C500

Google's NCSN++ model generates 256 × 256 church exteriors. Both platforms use the published FP32 checkpoint, 2,000 Score SDE VE steps, and one seeded CPU generator per image. [Published checkpoint](https://huggingface.co/google/ncsnpp-church-256/tree/819e60b10ad98bfeac12931806cca04645aa5699)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ncsnpp_church/run.sh --seed 42 --output-dir /outputs/ncsnpp_church
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 outputs from seeds 42–141 with the 300 original LSUN church outdoor validation JPEGs. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 80.0705 on C500 and 80.0050 on A100. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_church
```
