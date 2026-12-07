# DDPM Iris 256 on MetaX C500

DDPM Iris generates 256 × 256 RGB microscopy images. The launcher loads the published FP32 weights and uses the same 1,000 DDPM steps as the A100 runner. [Published checkpoint](https://huggingface.co/nakajimayoshi/ddpm-iris-256/tree/e9faef072ab77399ba9546f73b7961d861f7884f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_iris_256/run.sh --seed 42 --output-dir /outputs/iris
```

The [IDR0160 evaluation](../../../../evaluation/idr0160/README.md) generates 100 images from seeds 42–141 and compares them with 100 public microscopy crops. Clean-FID scores both runs on the CPU. The archived KID was 0.193763 on C500 and 0.193759 on A100.

```sh
python3 -m evaluation.idr0160.evaluate_MUXIC500
```
