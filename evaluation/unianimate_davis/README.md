# UniAnimate-DiT on DAVIS-2017

The evaluation uses breakdance, dance-twirl, and parkour from the DAVIS-2017 validation split. Each clip supplies its first frame and 81 evenly spaced pose guides. Frames are center-cropped to 832×480. Generation uses seeds 42–44, 50 denoising steps, and 15 fps.

```bash
GPU_ID=0 python3 -m evaluation.unianimate_davis.evaluate
```

PCK@0.10 pools joints across all 243 frames. It compares the first DWPose candidate to the automatic guide in each frame. The match radius is 10% of the guide's body-box diagonal. The archived A100 run matched 2,800 of 4,338 joints and scored 0.6454587367450438. This measures agreement with the automatic guides. Training overlap is unknown.

[DAVIS-2017](https://davischallenge.org/challenge2017/index.html) · [ONNX checkpoints](https://huggingface.co/ZheWang123/UniAnimate-DiT)

On C500, use the shared image and select the allocated render node. This
entry point prepares the same three clips and scores their pose agreement
on CPU. The C500 run matched 2,716 of 4,338 joints for a score of 0.626095.
[C500 inference](../../tianyi/platforms/MUXI_C500/unianimate_dit/README.md)

```sh
python3 -m evaluation.unianimate_davis.evaluate_MUXIC500
```
