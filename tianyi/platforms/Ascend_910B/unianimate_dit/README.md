# UniAnimate-DiT on Ascend 910B

```sh
bash tianyi/platforms/Ascend_910B/unianimate_dit/run.sh \
    --requests /workspace/tianyi/models/unianimate_dit/sample-request.jsonl
python3 -m evaluation.unianimate_davis.evaluate_ascend910b --model unianimate_dit
```

The [example](../../../models/unianimate_dit/sample-request.jsonl) downloads
[Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) and the
[UniAnimate LoRA](https://huggingface.co/ZheWang123/UniAnimate-DiT) and writes
`outputs/unianimate.mp4`. Evaluation downloads DAVIS 2017 and DWPose, then
reports PCK@0.10 over 243 frames in `outputs/unianimate_davis/pose_pck.json`.
