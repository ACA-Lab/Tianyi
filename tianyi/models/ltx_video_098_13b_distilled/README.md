# LTX-Video 0.9.8 13B Distilled

Euler ancestral uses the author’s explicit eight-step base and four-step refinement schedules. The workflow conditions the 768 × 512 base latent on the reference image, upsamples it with the 0.9.8 spatial upscaler, then refines and encodes 97 frames at 1280 × 852 and 24 fps. The original JPEG is passed to the graph at its native size. [Checkpoint and upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) · [Sampling workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx_video_098_13b_distilled/run.sh --image /workspace/tianyi/models/ltx_video_098_13b_distilled/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_video_098_13b_distilled/sample.mp4
```

All 15 videos from `M001117-i2v-04` decoded successfully. The mean over ten VBench I2V dimensions was **0.868801**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_video_098_13b_distilled
```
