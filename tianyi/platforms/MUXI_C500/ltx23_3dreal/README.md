# LTX-2.3 3DREAL on MetaX C500

3DREAL restyles a rendered clip while following its motion. The shared
A100 workflow uses the Strong v2 adapter at strength 1 and the distilled
adapter at 0.5. It takes the first 17 frames of a 640 × 320 source clip
and uses eight Euler ancestral CFG++ steps at CFG 4. Sampling runs in
BF16 and the CPU VAE decodes in FP32. Output is saved at 24 fps.
[3DREAL adapter](https://huggingface.co/fal/LTX-2.3-3DREAL-LoRA/tree/ec65f04eb6cb0bac1bb66fe69a0b94aa8b30d979) ·
[LTX-2.3 weights](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. Put an
MP4 with at least 17 frames at 640 × 320 in `outputs/render.mp4`.

```sh
tianyi/platforms/MUXI_C500/ltx23_3dreal/run.sh --video /outputs/render.mp4 \
  --prompt '3DREAL. Make the rendered scene photorealistic and preserve its motion.' \
  --seed 42 --output /outputs/stylized.mp4
```

The [Kubric evaluation](../../../../evaluation/kubric_motion_preservation/README.md)
downloads the same 15 validation clips and scores how often generated
motion is within 45° of the source motion. The paired CPU scores were
0.72403 on C500 and 0.72436 on A100.

```sh
python3 -m evaluation.kubric_motion_preservation.evaluate_MUXIC500
```
