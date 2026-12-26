# Wan2.1 VACE 1.3B on MetaX C500

[Wan2.1 VACE](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers)
generates a video between two keyframes. The runner uses your image as
the first frame and the final frame of the [UniAnimate-DiT example](https://raw.githubusercontent.com/ali-vilab/UniAnimate-DiT/61d882c25385042f0cf5bcdaf6853238d9756d68/data/videos/source_video.mp4)
as the last. It downloads the checkpoint and example video on first use.

## Inference

[Build the shared image and select a card](../README.md#setup).

Example input · [bear.jpg](../../../models/wan21_vace_1_3b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_vace_1_3b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_vace_1_3b/sample.mp4
```

The [A100 sampler](../../../models/wan21_vace_1_3b/infer.py) fills the 79
intermediate frames at 480 × 768 and saves all 81 frames at 16 fps.
Both platforms use 30 UniPC steps, guidance 5 and flow shift 3.
The pipeline runs in BF16 with an FP32 VAE and keeps the transformer's
designated full-precision parameters in FP32.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 reference
images and prompts with CPU seeds 42–56. The GPU evaluator reports the
mean of ten dimensions in `outputs/wan21_vace_1_3b/vbench-i2v15-muxic500/vbench_metrics.json`.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_1_3b
```
