# VBVR-Wan2.2 on MLU590

[VBVR-Wan2.2](https://huggingface.co/Video-Reason/VBVR-Wan2.2) generates a video from a reference image and a prompt. It uses two BF16 denoisers and an FP32 VAE. The [A100 configuration](../../../models/vbvr_wan22/config.json) requests 96 frames. The temporal VAE rounds this to 97 frames at 16 fps.

## Inference

From the repository root, run the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) with the following command. The first run downloads the weights from Hugging Face.

Example input · [bear.jpg](../../../models/vbvr_wan22/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/vbvr_wan22/run.sh \
  --image /workspace/tianyi/models/vbvr_wan22/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/vbvr.mp4
```

The pipeline runs 50 UniPC steps at 1024 × 1024 with guidance 5. It moves each model to the MLU when needed. The CPU generates the initial noise and solves the 2 × 2 UniPC coefficient systems in FP32.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model vbvr_wan22
```

The evaluator uses 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/README.md) with seeds 42–56. The mean over ten dimensions was 0.892153 on MLU590 and 0.889230 on A100.
