# MotionStreamer on MetaX C500

MotionStreamer turns a text description into human motion. The C500 launcher
uses the same FP32 transformer, causal decoder and Sentence-T5-XXL encoder as
A100. Each output contains the normalized 272D sequence and recovered 22-joint
coordinates at 30 FPS. [Checkpoint](https://huggingface.co/lxxiao/MotionStreamer/tree/24631098fe096ab55c4d95a3af410397bb05109a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/motionstreamer/run.sh \
  --prompt "a person walks forward and raises both arms" --seed 42 \
  --output-dir /outputs/motionstreamer
```

The evaluation generates motions for 15 fixed HumanML3D-272 test captions and
uses the author's TMR evaluator on CPU. [Evaluation](../../../../evaluation/humanml3d_tmr/README.md)

```sh
python3 -m evaluation.humanml3d_tmr.evaluate_MUXIC500
```
