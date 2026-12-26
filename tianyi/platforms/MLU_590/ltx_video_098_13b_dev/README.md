# LTX-Video 0.9.8 13B Dev on MLU590

LTX-Video animates a reference image with a text prompt. The workflow uses the gradient-estimation sampler and splits the 30-step linear-quadratic schedule at step 18. It upsamples the first-stage latent, refines it, and writes a 97-frame MP4 at 1280 × 852 and 24 fps. Both platforms use the same workflow and pinned Hugging Face weights. [Checkpoint and upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) · [Workflow](../../../models/ltx_video_098_13b_dev/workflow.json)

## Inference

Example input · [bear.jpg](../../../models/ltx_video_098_13b_dev/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx_video_098_13b_dev/run.sh \
  --image /workspace/tianyi/models/ltx_video_098_13b_dev/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx-dev.mp4
```

## Evaluation

The evaluator downloads the official VBench I2V inputs, generates 15 clips on the MLU590, then scores them on the CPU. The archived ten-dimension mean was 0.830551 on MLU590 and 0.830635 on A100. [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_video_098_13b_dev
```
