# LTX 2.3 Image to Video on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2.3) and generates 121 frames at 960 × 544 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_image_to_video/run.sh --image /workspace/tianyi/models/ltx23_image_to_video/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_image_to_video/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_image_to_video
```
