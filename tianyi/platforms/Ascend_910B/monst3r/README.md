# MonST3R on Ascend 910B

[MonST3R](https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/) estimates the first view’s point map and confidence.

```bash
frames=/workspace/tianyi/models/monst3r
bash tianyi/platforms/Ascend_910B/monst3r/run.sh --first "$frames/kitchen-00.jpg" --second "$frames/kitchen-08.jpg" --output /outputs/points.npz
```

[Measure depth AbsRel using NYUv2 frame 000001 for both views](../../../../evaluation/nyuv2_repeated_frame/).

```bash
python3 -m evaluation.nyuv2_repeated_frame.evaluate_ascend910b --model monst3r
```
