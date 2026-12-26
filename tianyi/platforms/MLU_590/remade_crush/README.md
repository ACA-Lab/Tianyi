# Remade Crush on MLU590

[Crush](https://huggingface.co/Remade-AI/Crush/tree/1fc27c908c3e631664b157454a0a185213c6688e)
is a Wan2.1 I2V 14B LoRA that animates a subject being compressed. The
[shared workflow](../../../models/remade_wan_i2v.json) uses LoRA strength 1,
30 Euler steps, CFG 6 and shift 5. It makes 33 frames at 480 × 320 and saves
an 8 fps H.264 video.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The runner downloads
the scaled FP8 base and LoRA from Hugging Face. The CPU unpacks FP8 weights
to FP16. The MLU caches up to 28 GiB of these weights during denoising and
releases the cache after each clip.

Example input · [bear.jpg](../../../models/remade_crush/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/remade_crush/run.sh \
  --image /workspace/tianyi/models/remade_crush/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/crush.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads the 15
reference images and uses the original prompts and seeds. The CPU scorer
keeps CLIP in mixed precision for background consistency and aesthetic
quality. The ten-dimension mean was **0.762457** on MLU590 and
**0.760910** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_crush
```
