# VBVR-Wan2.2

The model generates 97 frames at 1024 × 1024 and 16 fps with 50 denoising steps and CFG 5. The archived run uses one A100, model CPU offload, a BF16 pipeline and an FP32 VAE. The pinned public revision has the same inference files as the archived snapshot. [Model](https://huggingface.co/Video-Reason/VBVR-Wan2.2/tree/d98d411fd98e864f47101390c620fd4bf5c35f05) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/vbvr_wan22/run.sh --image /workspace/tianyi/models/vbvr_wan22/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/vbvr.mp4
python3 evaluation/vbench_i2v/evaluate.py --model vbvr_wan22
```

Run `M002167-i2v-06` scored **0.889229522912** across 10 VBench I2V dimensions on 15 reference-image and prompt pairs. [Evaluation](../../../evaluation/vbench_i2v/README.md)
