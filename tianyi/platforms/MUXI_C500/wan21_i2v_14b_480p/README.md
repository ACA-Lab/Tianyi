# Wan2.1 I2V 14B 480P on MetaX C500

[Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers)
animates a reference image using a text prompt. The transformer and text
encoder use BF16. The image encoder and VAE use FP32. C500 encodes the
first frame on CPU and transfers its VAE cache to the card for the remaining
frames.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) for one card.
The first run downloads the checkpoint
specified in the [A100 configuration](../../../models/wan21_i2v_14b_480p/config.json).
The pipeline uses 50 UniPC steps, guidance 5 and a CPU generator.

Example input · [bear.jpg](../../../models/wan21_i2v_14b_480p/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_i2v_14b_480p/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_14b_480p/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 square
reference images. Each produces 81 frames at 624 × 624 and 16 fps.
The CPU scorer reports the mean of ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_14b_480p
```
