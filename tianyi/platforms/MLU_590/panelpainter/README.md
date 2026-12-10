# PanelPainter V3

[PanelPainter V3](https://huggingface.co/Kokoboyaw/PanelPainter-Project/tree/89ca5963c6924dae442445e6685443acf02b85e2)
applies edits to an existing image with Qwen Image Edit 2511 and the four-step
Lightning adapter. The ComfyUI graph scales the source to a 1536-pixel longest
edge, then samples with four Euler steps, CFG 1, and CPU-seeded noise. The
launcher downloads the pinned weights to the shared Hugging Face cache.

```sh
bash tianyi/platforms/MLU_590/panelpainter/run.sh \
    --image /outputs/input.jpg --prompt "Turn this scene into a painted comic panel." \
    --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) prepares the
same 50 fixtures as the A100 run and scores the output images.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model panelpainter
```
