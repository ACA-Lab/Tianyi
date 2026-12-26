# Kokoboyaw PanelPainter V3

PanelPainter uses Qwen-Image-Edit-2511 BF16 with the four-step FP32 Lightning adapter and the author's V3 adapter. The graph scales the source to a 1536-pixel longest edge using Lanczos and rounds the dimensions to multiples of eight. The integrated Qwen sampler receives the original editing instruction, an empty negative prompt and CPU-seeded noise. It takes four Euler steps with the simple schedule, CFG 1, denoising strength 1 and AuraFlow shift 3. [Model](https://huggingface.co/Kokoboyaw/PanelPainter-Project/tree/89ca5963c6924dae442445e6685443acf02b85e2) · [Sampler](https://github.com/luguoli/ComfyUI-Qwen-Image-Integrated-KSampler/tree/7cb9eae904234fd26d3240195eae01a2f0d1950f)

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/panelpainter/run.sh \
  --image /workspace/tianyi/models/panelpainter/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model panelpainter
```

Run `M001024-edit-07` evaluated 50 images with two A100-SXM4-40GB GPUs visible to ComfyUI. The ImgEdit Judge mean was **3.84/5 (0.768)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
