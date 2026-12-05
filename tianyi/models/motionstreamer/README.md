# MotionStreamer

[MotionStreamer](https://github.com/zju3dv/MotionStreamer) generates human motion from text. The A100 CUDA 12.4 entry point uses the authors' HumanML3D-272 text-to-motion transformer and causal decoder. Each output contains the normalized 272D sequence and recovered 22-joint coordinates at 30 FPS. Model weights and normalization statistics download on first use.

```bash
tianyi/models/motionstreamer/run.sh \
  --prompt "a person walks forward and raises both arms" \
  --output-dir /outputs/motionstreamer

python -m evaluation.humanml3d_tmr.evaluate
```

The archived evaluation uses one A100 for generation and CPU scoring. It uses a fixed 15-caption subset of the [authors' HumanML3D-272 test split](https://huggingface.co/datasets/lxxiao/272-dim-HumanML3D), drawn with shuffle seed 42 and the original loader's length filter. TMR evaluates text-to-motion retrieval in the 15-item pool using the official evaluator weights. Archived R@1 is 1.0 for generated motions and 0.3333 for the corresponding reference motions. These scores describe the 15-item pool. The dataset is for academic use.

Run the evaluation with `--score-only` to score the existing motions in its output directory.
