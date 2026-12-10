# Krea 2 Depth ControlNet

Edit the content or style of an image while retaining its depth structure.
The native pipeline runs on one A100. It estimates depth from the input,
then runs Krea 2 Turbo with the depth-control LoRA for eight denoising steps.
The launcher uses the shared CUDA 12.4 image and downloads the pinned
upstream source and weights.

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/krea2_depth_controlnet/run.sh \
    --image /workspace/tianyi/models/krea2_depth_controlnet/source.jpg \
    --prompt "Render the scene as a hand-painted miniature." \
    --seed 42 --output outputs/edited.png
```

```bash
python3 -m evaluation.imgedit.evaluate --model krea2_depth_controlnet
```

The fixed ImgEdit single-turn subset uses 50 distinct source images and their
original instructions. ImgEdit Judge scores the outputs on three dimensions
per image. The archived 50-image mean was **2.75 / 5 = 0.55**.

[Author code](https://github.com/Tanmaypatil123/Krea-2-controlnet/tree/909682ae0bdd9eb87c8258894c0003224db00d0b) · [LoRA weights](https://huggingface.co/Patil/Krea-2-depth-controlnet/tree/21889413aa7282a6e78bd510247cceccad034b24)
