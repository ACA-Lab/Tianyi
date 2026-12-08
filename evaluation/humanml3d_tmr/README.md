# HumanML3D-272 text-to-motion retrieval

The evaluator uses 15 captions from the HumanML3D-272 test split and seeds
42–56 in sample order. It compares text and motion embeddings using the
official MotionStreamer TMR encoders on CPU. R-Precision@1 is the fraction of
captions whose corresponding motion ranks first in the 15-item pool.
[Dataset](https://huggingface.co/datasets/lxxiao/272-dim-HumanML3D)

```sh
python3 -m evaluation.humanml3d_tmr.evaluate
MUXI_RENDER_DEVICE=/dev/dri/renderD128 python3 -m evaluation.humanml3d_tmr.evaluate_MUXIC500
```

Use `--score-only` to evaluate motions already in the output directory. The
archived C500 and A100 runs both reach R-Precision@1 of 1.0 on these 15 captions.
