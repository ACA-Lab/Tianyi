# FakeVace2.2 on MetaX C500

FakeVace2.2 turns a text prompt into an 81-frame, 832 × 480 video at 16 fps.
The shared ComfyUI workflow uses the high- and low-noise FP16 checkpoints for
20 Euler steps each, with the simple scheduler, guidance 5, and shift 5. The
Wan VAE decodes in BF16. [FakeVace2.2 checkpoints](https://huggingface.co/CCP6/FakeVace2.2/tree/3e81b34645e875af8a98e4a878e53560e38c7908)
· [Wan encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the shared image from the repository root and set the render node for
your C500. The launcher downloads the model weights on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/fakevace_22/run.sh \
  --prompt 'a car driving down a road' --seed 42 --output /outputs/fakevace.mp4
```

The evaluation generates the same 15 prompt and seed pairs as A100, then
scores the videos on CPU across the 16 VBench dimensions.
[VBench setup and fixtures](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fakevace_22
```
