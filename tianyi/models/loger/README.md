# LoGeR

Estimate camera geometry from RGB frames using LoGeR’s native test-time updates and sliding-window attention. The NPZ retains the local point maps and other tensor outputs. The launcher downloads the author implementation on startup. [Checkpoint](https://huggingface.co/Junyi42/LoGeR/tree/a216ea49123e05cc3281a6237aef7d4bc4ca7550) · [Author implementation](https://github.com/Junyi42/LoGeR/tree/7685b7a41949e62ed8a69309642465aee4cb89ba)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/loger/run.sh --images /workspace/tianyi/models/loger/kitchen-00.jpg /workspace/tianyi/models/loger/kitchen-08.jpg --output /outputs/geometry.npz
python3 evaluation/seven_scenes_depth/evaluate.py --model loger
```

On one A100, the released weights yielded mean per-frame median-scale-aligned AbsRel **0.06703013554215431** on Chess test sequence 03, frames 0 and 10. Rescoring the saved two-frame prediction yielded 0.06703013926744461, a difference of 3.73 × 10⁻⁹. Each depth map is the z-coordinate of the model’s local points. [Evaluation](../../../evaluation/seven_scenes_depth/README.md)
