# Wan2.2 T2V A14B DFloat11 on MLU590

Wan2.2 uses one denoiser for high noise and another for low noise. The CPU holds the compressed weights between calls. The MLU restores each layer to BF16 and runs the denoising steps. The VAE runs in FP32.

## Inference

The first run downloads [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) and the [high-noise](https://huggingface.co/DFloat11/Wan2.2-T2V-A14B-DF11) and [low-noise](https://huggingface.co/DFloat11/Wan2.2-T2V-A14B-2-DF11) weights. The [A100 configuration](../../../models/wan22_t2v_a14b_dfloat11/config.json) sets 40 steps and guidance scales of 4 and 3. The output is an 81-frame, 1280 × 720 video at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan22_t2v_a14b_dfloat11/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b_dfloat11/sample.mp4
```

## Evaluation

Generate clips for the 15 fixed prompts and score them across all 16 [VBench dimensions](../../../../evaluation/vbench_t2v/README.md).

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_t2v_a14b_dfloat11
```
