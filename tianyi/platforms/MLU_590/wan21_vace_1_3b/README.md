# Wan2.1 VACE 1.3B Diffusers on MLU590

[Wan2.1 VACE 1.3B Diffusers](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1) fills the 79 frames between the input image and the last frame of the [UniAnimate example](https://raw.githubusercontent.com/ali-vilab/UniAnimate-DiT/61d882c25385042f0cf5bcdaf6853238d9756d68/data/videos/source_video.mp4). The pipeline downloads the example and uses 30 UniPC steps at guidance 5 and flow shift 3.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan21_vace_1_3b/config.json).

Example input · [bear.jpg](../../../models/wan21_vace_1_3b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_vace_1_3b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_vace_1_3b/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 480 × 768 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_1_3b
```

The mean across ten dimensions was **0.726926** on MLU590 and **0.724739** on A100.
Per-dimension scores are in `outputs/wan21_vace_1_3b/vbench-i2v15-mlu590/vbench_metrics.json`.
