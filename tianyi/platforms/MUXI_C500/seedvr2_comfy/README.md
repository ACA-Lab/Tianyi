# SeedVR2 Video Upscaler 7B on MetaX C500

SeedVR2 restores low-resolution video using groups of frames. This entry uses
the FP16 7B checkpoint with BF16 compute, five-frame batches, and tiled VAE
encoding and decoding. Set `MUXI_RENDER_DEVICE` to your allocated render node
and use the shared C500 image.

```bash
bash tianyi/platforms/MUXI_C500/seedvr2_comfy/run.sh \
    --video /outputs/input.mp4 --output-dir /outputs/seedvr2 --resolution 720
```

Place the input video in the host's `outputs` directory. The script downloads the
[author's checkpoints](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8)
and writes one PNG per frame.

```bash
python3 -m evaluation.reds_seedvr.evaluate_MUXIC500
```

The [REDS evaluator](../../../../evaluation/reds_seedvr/README.md) downloads
sequence 027 and scores its 100 frames in order. The archived C500 result was
21.3583 dB PSNR and 0.58754 SSIM.
