# THUDM CogVideoX-5B I2V on MetaX C500

CogVideoX-5B animates an input image from a text prompt. The C500 launcher reuses
the A100 pipeline with BF16 weights, 50 DDIM steps and guidance 6. It writes
49 frames at 720 × 480 and 8 fps. The first run downloads the pinned
[CogVideoX-5B I2V checkpoint](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and place the condition image
at `outputs/input.jpg`. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/thudm_cogvideox_5b_i2v/run.sh \
  --image /outputs/input.jpg --prompt 'Waves roll gently toward the shore' \
  --seed 42 --output /outputs/thudm_cogvideox_5b_i2v/sample.mp4
```

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
downloads the official condition images, generates 15 videos and scores all
ten dimensions with TF32 disabled in the judges. The archived C500 score was
0.867022, compared with 0.868970 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model thudm_cogvideox_5b_i2v
```
