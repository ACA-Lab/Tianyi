# LTX-2 Camera Control Jib Down on MetaX C500

Jib Down is a camera-motion adapter for LTX-2 19B. The workflow applies the
distilled LoRA to both the denoiser and text encoder and runs the camera LoRA
at strength 1. It generates 65 frames with audio at 576 × 320 and 24 fps using
eight Euler ancestral CFG++ steps and CFG 4.

With the shared C500 image and an allocated render node, run from the repository root.

```sh
tianyi/platforms/MUXI_C500/ltx2_camera_jib_down/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx2_camera_jib_down/sample.mp4
```

The launcher downloads the published weights on first use. [Camera adapter](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down/tree/e468d94d6f30c601e4d7784adfa4aa8685de84b3) · [LTX-2](https://huggingface.co/Lightricks/LTX-2) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_jib_down
```

VBench scored the 15 C500 clips **0.621946** and the archived A100 clips
**0.637849** with the same CPU evaluator. [Evaluation](../../../../evaluation/vbench_t2v/README.md)
