# ZenCtrl on MetaX C500

ZenCtrl generates a new scene from a subject image and a text prompt.
C500 shares the A100 inference code and downloads the same FLUX.1-schnell
base and subject LoRA. Both platforms use BF16, 1024 × 1024 images and
8 denoising steps. [FLUX.1-schnell base](https://modelscope.cn/models/black-forest-labs/FLUX.1-schnell) · [ZenCtrl weights](https://huggingface.co/fotographerai/zenctrl_tools)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node.

Example input · [mug.png](../../../models/zenctrl/mug.png)

```sh
TIANYI_OUTPUT_DIR=outputs/zenctrl bash tianyi/platforms/MUXI_C500/zenctrl/run.sh \
  --image /workspace/tianyi/models/zenctrl/mug.png \
  --prompt 'A studio photograph of this object on a white background' \
  --seed 42 --output /outputs/generated.png
```

Run the GSO-30 evaluation to measure whether the generated images
preserve the reference objects. Both platforms retrieved the correct
object first for **4 of 30** queries. [GSO-30 dataset and scoring](../../../../evaluation/zenctrl_gso30/README.md)

```sh
python3 -m evaluation.zenctrl_gso30.evaluate_MUXIC500
```
