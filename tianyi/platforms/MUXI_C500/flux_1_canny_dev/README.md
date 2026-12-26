# FLUX.1 Canny [dev] on MetaX C500

FLUX.1 Canny generates an image guided by a caption and an edge map. Both launchers use BF16 with CPU offload, CPU-seeded noise, 50 denoising steps and guidance 30 at 1,024 × 1,024 pixels. Accept the model's terms and set `HF_TOKEN` before the first run. [Hugging Face checkpoint](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev/tree/27c3d8bdc17509b47cf4fd9ba25ab1c7508a69a2)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [canny.png](../../../models/flux_1_canny_dev/canny.png)

```sh
bash tianyi/platforms/MUXI_C500/flux_1_canny_dev/run.sh \
  --image /workspace/tianyi/models/flux_1_canny_dev/canny.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/cyclist.png
```

The evaluation compares generated edges with the control maps for 100 COCO images. Mean edge F1 was 0.856681 on C500 and 0.856692 on A100. [Dataset and scoring](../../../../evaluation/flux_canny_coco/README.md)

```sh
python3 -m evaluation.flux_canny_coco.evaluate_MUXIC500 --model flux_1_canny_dev
```
