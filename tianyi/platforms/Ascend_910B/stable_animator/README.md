# StableAnimator on Ascend 910B

Use `--author-poses` for the first 16 poses from [StableAnimator](https://huggingface.co/FrancisRing/StableAnimator), or `--poses DIR` for numbered `frame_*.png` files. The face encoder also uses weights from [SkyReels-A1](https://huggingface.co/Skywork/SkyReels-A1/tree/6cee256d5ea38dbbe87ff026566c95b6401d3124/eval/face_encoder) and [facexlib](https://huggingface.co/leonelhs/facexlib).

```sh
tianyi/platforms/Ascend_910B/stable_animator/run.sh \
  --image /workspace/tianyi/models/stable_animator/avatar.png --author-poses --output /outputs/animation.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model stable_animator --expected-frames 16
```

The 15 [VBench I2V images](../../../../evaluation/vbench_i2v/) share one pose sequence. At 512 × 512 and 8 fps, the ten-dimension mean was **0.748407** on 910B and **0.748454** on A100.
