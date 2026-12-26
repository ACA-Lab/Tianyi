# VBVR-LTX 2.3 on MLU590

[VBVR-LTX](https://huggingface.co/Video-Reason/VBVR-LTX2.3-diffsynth/tree/05d6c61f4b53612c308bfa784e6e83ba6438d01a) adds a LoRA to LTX 2.3 for image-to-video generation with sound. The reference image fixes the first frame. The MLU and A100 runs share the [sampling settings and weight revisions](../../../models/vbvr_ltx23/config.json).

## Inference

Build the shared MLU590 image with Cambricon FlashAttention 2. The first run downloads LTX 2.3 and Gemma 3 from ModelScope and the LoRA from Hugging Face. The [author's pipeline](https://github.com/Video-Reason/VBVR-Wan2.2/tree/14883ca418249c2d36e48c9f7935b93a87df047a) runs 40 steps in BF16 and writes 33 frames at 576 × 320 with audio at 16 fps.

Example input · [bear.jpg](../../../models/vbvr_ltx23/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/vbvr_ltx23/run.sh \
  --image /workspace/tianyi/models/vbvr_ltx23/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/vbvr-ltx23.mp4
```

## Evaluation

The [VBench I2V runner](../../../../evaluation/vbench_i2v/README.md) generates 15 clips with seeds 42–56 and reports the mean of ten dimension scores.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model vbvr_ltx23
```
