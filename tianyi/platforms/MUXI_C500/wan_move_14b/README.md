# Wan-Move 14B on MetaX C500

Wan-Move turns a first frame, point trajectories, visibility flags and a prompt
into a video. The C500 launcher uses the [A100 inference code](../../../models/wan_move_14b/infer.py)
and downloads the [Wan-Move checkpoint](https://huggingface.co/Ruihang/Wan-Move-14B-480P/tree/63a21fd3f4f1e6c6104e29f6b8d9b8ce3d635456)
on first use. It runs 40 UniPC steps with BF16 and model CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your card's render node. Supply track coordinates in
pixels of the original image. The script scales the frame and tracks to
640 × 368 and writes an 81-frame video at 16 fps.

Example inputs · [moving-mug.png](../../../models/wan_move_14b/moving-mug.png) · [moving-mug-tracks.npy](../../../models/wan_move_14b/moving-mug-tracks.npy) · [moving-mug-visible.npy](../../../models/wan_move_14b/moving-mug-visible.npy)

```sh
bash tianyi/platforms/MUXI_C500/wan_move_14b/run.sh \
  --image /workspace/tianyi/models/wan_move_14b/moving-mug.png \
  --track /workspace/tianyi/models/wan_move_14b/moving-mug-tracks.npy \
  --visibility /workspace/tianyi/models/wan_move_14b/moving-mug-visible.npy \
  --prompt 'A mug slides to the right.' \
  --seed 42 --output /outputs/wan_move.mp4
```

## Evaluation

The [MoveBench PSNR evaluation](../../../../evaluation/movebench_psnr/README.md)
uses 15 single-object clips and seeds 42–56. C500 averaged **16.218691 dB**
on this low-resolution subset.

```sh
python3 -m evaluation.movebench_psnr.evaluate_MUXIC500
```
