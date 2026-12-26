# PanelPainter V3 on MetaX C500

PanelPainter V3 edits and colors illustration panels using Qwen Image
Edit 2511 and the author's LoRA. Both platforms run the same workflow
with the BF16 backbone, FP32 four-step Lightning adapter and original
V3 adapter. The graph resizes the source to a 1536-pixel longest edge
with Lanczos and rounds each dimension to a multiple of eight.
[PanelPainter V3 weights](https://huggingface.co/Kokoboyaw/PanelPainter-Project/tree/89ca5963c6924dae442445e6685443acf02b85e2)

Use the shared C500 image from the repository root. The sampler uses four
Euler steps, the simple schedule, CFG 1 and a CPU seed. The launcher
downloads the checkpoints and adapters from Hugging Face.

Example input · [castle.jpg](../../../models/panelpainter/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/panelpainter/run.sh \
  --image /workspace/tianyi/models/panelpainter/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/panel-color.png
```

The evaluator uses the same 50 ImgEdit images, instructions, seeds and
Judge rubric as A100. The mean normalized Judge score was 0.768 on A100
and 0.782 on C500.
[ImgEdit dataset and evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model panelpainter
```
