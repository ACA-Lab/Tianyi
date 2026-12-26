# HumanML3D-272 text-to-motion retrieval

The evaluator uses 15 captions from the HumanML3D-272 test split and seeds
42–56 in sample order. It compares text and motion embeddings using the
official MotionStreamer TMR encoders on CPU. R-Precision@1 is the fraction of
captions whose corresponding motion ranks first in the 15-item pool.
[Dataset](https://huggingface.co/datasets/lxxiao/272-dim-HumanML3D)

For C500, [select your assigned GPU](../../tianyi/platforms/MUXI_C500/README.md#setup) before running the evaluation.

```sh
python3 -m evaluation.humanml3d_tmr.evaluate
python3 -m evaluation.humanml3d_tmr.evaluate_MUXIC500
```

Use `--score-only` to evaluate motions already in the output directory. The
archived C500 and A100 runs both reach R-Precision@1 of 1.0 on these 15 captions.
