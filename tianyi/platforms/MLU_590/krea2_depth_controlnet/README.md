# Krea 2 Depth ControlNet on MLU590

Krea 2 Depth ControlNet edits the content or style of an image while retaining
its depth structure. Depth Anything V2 extracts the depth map, and Krea 2 Turbo
applies the depth LoRA over eight denoising steps with guidance 0 and mu 1.15.
The shared MLU590 image downloads the pinned pipeline and weights on first use.
[Author code](https://github.com/Tanmaypatil123/Krea-2-controlnet/tree/909682ae0bdd9eb87c8258894c0003224db00d0b) · [Base](https://modelscope.cn/models/krea/Krea-2-Turbo/files) · [LoRA](https://huggingface.co/Patil/Krea-2-depth-controlnet/tree/21889413aa7282a6e78bd510247cceccad034b24)

Example input · [source.jpg](../../../models/krea2_depth_controlnet/source.jpg)

```sh
bash tianyi/platforms/MLU_590/krea2_depth_controlnet/run.sh \
  --image /workspace/tianyi/models/krea2_depth_controlnet/source.jpg \
  --prompt 'Render the scene as a hand-painted miniature.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator downloads the [ImgEdit dataset](https://huggingface.co/datasets/sysuyy/ImgEdit)
and scores the same 50 single-turn cases as A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model krea2_depth_controlnet
```
