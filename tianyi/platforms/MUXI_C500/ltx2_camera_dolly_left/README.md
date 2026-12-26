# LTX-2 Camera Control Dolly Left on MetaX C500

The camera-control LoRA generates a shot with leftward camera movement.
A 20-step pass at 512 × 320 feeds a 2× latent upscaler and a three-step
second pass. Both passes use the same seed and the RES4LYF `res_2s` sampler.
The output contains 121 frames with audio at 1024 × 640 and 24 fps.

With the shared C500 image and an allocated render node, run from the
repository root. The launcher downloads the published checkpoints on first
use. [Camera adapter](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left/tree/75cdba2244db6e2934d06095dd8bb6efa33006f6) · [LTX-2](https://huggingface.co/Lightricks/LTX-2)

```sh
tianyi/platforms/MUXI_C500/ltx2_camera_dolly_left/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx2_camera_dolly_left/sample.mp4
```

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_camera_dolly_left
```

The evaluator uses the 15 frozen prompts and scores the 16 VBench dimensions.
[Evaluation](../../../../evaluation/vbench_t2v/README.md)
