# HY-Motion-1.0

M002028 synthesizes a full-body motion from a text prompt with Tencent’s full HY-Motion-1.0 checkpoint, Qwen3-8B and CLIP-L. The A100 configuration generates 120 frames in 50 Euler steps at guidance scale 5. It uses the supplied text directly. The output directory contains a native SMPL motion archive and its metadata. [Publisher’s model](https://huggingface.co/tencent/HY-Motion-1.0) · [Author’s implementation](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/4e426f5a1021cbcf7f375458c37b840ee7225229)

```sh
bash tianyi/models/hy_motion_1_0/run.sh --prompt "A person raises both hands overhead and then lowers them." --output-dir /outputs/motion
python3 evaluation/hy_motion_ssae/evaluate.py
```

One A100 generated the 100 motions and ran the Qwen2.5-VL-3B judge in a separate stage. The question-level SSAE Yes rate was **0.7314814815**. [Evaluation](../../../evaluation/hy_motion_ssae)
