# Bernini-R LightX2V 4-step on MetaX C500

Bernini-R generates video from text using separate NVFP4 experts for the
high- and low-noise parts of sampling. Each expert runs two DPM++ 2M SDE
steps with the SGM uniform schedule, CFG 1, shift 8 and its own LoRA at
strength 1. C500 uses the same FP16 NVFP4 emulation, FP16 text encoding
and BF16 VAE decoding as the A100 workflow, producing 49 frames at
720 × 480 and 16 fps.
[Model weights](https://huggingface.co/rzgar/Bernini-R-nvfp4/tree/ac372a94115cb661bf7c0e719cafadff9f77d992) ·
[LoRAs](https://huggingface.co/rzgar/Bernini-R-LightX2V-4step-loras/tree/c17ea315dcd83e3cd98f852f41be47deb58ad667)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
launcher downloads the weights on first use.

```sh
tianyi/platforms/MUXI_C500/bernini_r_lightx2v_4step/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15
prompts and seeds 42–56 as on A100. The CPU scorer checks all 49 frames in
each video. The 16-dimension mean was 0.60543 on C500 and 0.61982 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_lightx2v_4step
```
