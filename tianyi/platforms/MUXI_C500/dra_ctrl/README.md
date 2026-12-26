# DRA-Ctrl on MetaX C500

DRA-Ctrl uses HunyuanVideo-I2V and a style-transfer LoRA to edit a
reference image from a description and an editing instruction. Both
platforms use the author's BF16 pipeline with CPU offloading, 50 steps
and guidance 6 to produce a 512 × 512 image.
[Base weights](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-I2V/tree/fb9d287ef02fe6d39f2e23df6dcec1294e6c28d2) ·
[Style-transfer LoRA](https://huggingface.co/Kunbyte/DRA-Ctrl/tree/0accb2409f5ee79d017c5dc9e9799e30a18a047e)

Run from the repository root with the shared C500 image. Give the
launcher the source image, its description and the requested edit.

Example input · [source.jpg](../../../models/dra_ctrl/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dra_ctrl/run.sh \
  --image /workspace/tianyi/models/dra_ctrl/source.jpg \
  --source-description 'A stone castle on a rocky hill.' \
  --prompt 'Render the scene in claymation style.' \
  --seed 42 --output /outputs/dra-ctrl.png
```

The evaluator uses the frozen descriptions for the same 50 ImgEdit
images, edit instructions and seeds as A100. Mean normalized Judge scores
were 0.462 on A100 and 0.476 on C500.
[ImgEdit dataset and evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dra_ctrl
```
