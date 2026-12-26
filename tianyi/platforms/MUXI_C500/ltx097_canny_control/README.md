# LTX-Video 0.9.7 Canny Control on MetaX C500

This LTX-Video IC-LoRA turns a reference image and a text prompt into a video.
It uses the image's Canny edges as a static guide. The same first-pass
workflow runs on C500 and A100 and outputs 17 frames at 896 × 512 and 24 fps.
[Lightricks model card](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-canny-13b-0.9.7)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher
downloads the base model, Canny LoRA and T5 encoder from Hugging Face.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/ltx097_canny_control/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx097_canny_control/run.sh \
  --image /workspace/tianyi/models/ltx097_canny_control/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/canny.mp4
```

## Evaluation

The VBench I2V evaluator builds the same static controls for all 15
reference images and scores the complete 17-frame clips on CPU. The
ten-dimension mean was 0.733056 on C500 and 0.713318 on A100.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx097_canny_control
```
