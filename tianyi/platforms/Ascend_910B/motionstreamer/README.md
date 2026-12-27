# MotionStreamer on Ascend 910B

Generate 272D motion and 22-joint coordinates at 30 FPS. The first run downloads [MotionStreamer](https://huggingface.co/lxxiao/MotionStreamer), [Sentence-T5-XXL](https://huggingface.co/sentence-transformers/sentence-t5-xxl) and [HumanML3D-272](https://huggingface.co/datasets/lxxiao/272-dim-HumanML3D) statistics.

```bash
tianyi/platforms/Ascend_910B/motionstreamer/run.sh \
    --prompt "a person walks forward and raises both arms" --output-dir /outputs/motionstreamer
```

The TMR evaluator uses [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) to rank generated and reference motions for 15 test captions. The dataset is for academic use. Add `--score-only` to reuse generated motions.

```bash
python3 -m evaluation.humanml3d_tmr.evaluate_ascend910b
```
