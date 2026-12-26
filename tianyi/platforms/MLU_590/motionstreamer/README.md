# MotionStreamer on MLU590

[MotionStreamer](https://huggingface.co/lxxiao/MotionStreamer/tree/24631098fe096ab55c4d95a3af410397bb05109a) turns a caption into a sequence of human poses at 30 fps. The sampler uses guidance 4 and a stopping threshold of 0.1.

## Inference

Run from the repository root. Each row in `outputs/motion.npy` holds 272 normalized HumanML3D features for one frame.

```bash
tianyi/platforms/MLU_590/motionstreamer/run.sh \
    --prompt "A person walks slowly forward" --seed 42 --output /outputs/motion.npy
```

## Evaluation

The evaluator generates one motion for each of 15 [HumanML3D](https://huggingface.co/datasets/lxxiao/272-dim-HumanML3D) test captions. TMR ranks the 15 motions for each caption.

```bash
python3 evaluation/humanml3d_tmr/evaluate_MLU590.py --model motionstreamer
```

Both platforms ranked the matching motion first for all 15 captions (R-Precision@1 of 1.000 on this pool).
