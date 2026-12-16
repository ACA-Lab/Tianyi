# Wan2.2 T2V-A14B Native on MetaX C500

Wan2.2 uses separate high- and low-noise experts to generate video from text. The [A100 configuration](../../../models/wan22_t2v_a14b_native/config.json) uses 40 UniPC steps, shift 12 and guidance scales 3 and 4. Both experts run under BF16 autocast with the text encoder on CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICES` to two comma-separated render nodes in the same device group. The first run downloads the [Wan2.2 checkpoint](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan22_t2v_a14b_native/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The two cards share denoising through FSDP and Ulysses. Each worker exits before the VAE decodes the FP32 latent on the first card. This frees the memory held by the two experts. The launcher removes the temporary latent after each clip.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42 through 56. Each clip contains 17 frames at 832 × 480 and 16 fps. The CPU scorer averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_native
```
