# Remade Robot Face Reveal on MetaX C500

This Wan2.1 LoRA animates a portrait to reveal a robotic face. The C500 workflow uses the same scaled FP8 base and LoRA strength of 1 as the A100 workflow. It reproduces the A100 random sequence when rounding the LoRA updates to FP8.

## Inference

[Build the shared image](../README.md#setup) from the repository root, choose the render node for your card.

Example input · [bear.jpg](../../../models/remade_robot_face_reveal/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_robot_face_reveal/run.sh \
  --image /workspace/tianyi/models/remade_robot_face_reveal/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/reveal.mp4
```

The first run downloads [Robot Face Reveal](https://huggingface.co/Remade-AI/Robot-Face-Reveal/tree/5fdcf9c3b1ee3db52f5c9aaa7ce71c5b9b840bf3) and the [Wan2.1 weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d). The sampler runs 30 Euler steps with CFG 6 and shift 5. The video contains 33 frames at 480 × 320 and 8 fps.

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_robot_face_reveal
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) scored **0.78587** on C500 and **0.78709** on A100 across 15 clips.
