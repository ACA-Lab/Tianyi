# WindowSeat on MetaX C500

WindowSeat removes reflections from photographs. It uses a Qwen-Image-Edit-2509 transformer with the authors' LoRA and fixed text embeddings. Both platforms use BF16 and process images in tiles with a 768-pixel short edge. The inference script downloads the [base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and [WindowSeat weights](https://huggingface.co/huawei-bayerlab/windowseat-reflection-removal-v1-0).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500). Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes.

Example input · [reflections](../../../models/windowseat/reflections/)

```sh
bash tianyi/platforms/MUXI_C500/windowseat/run.sh \
  --input /workspace/tianyi/models/windowseat/reflections --output /outputs/windowseat
```

The [reflection removal evaluation](../../../../evaluation/windowseat/README.md) downloads Nature, Real20 and SIR2-500 and evaluates 540 paired images with seed 42 and batch size 2.

```sh
python3 -m evaluation.windowseat.evaluate_MUXIC500
```
