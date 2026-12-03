# Bernini-R LightX2V 4-step LoRAs

The high- and low-noise adapters run on the matching NVFP4 Bernini-R experts. Each expert handles two DPM++ 2M SDE steps with the SGM uniform schedule, CFG 1 and shift 8. The A100 uses ComfyUI’s emulated NVFP4 operations and produces 49 frames at 720 × 480 and 16 fps. [Adapters](https://huggingface.co/rzgar/Bernini-R-LightX2V-4step-loras/tree/c17ea315dcd83e3cd98f852f41be47deb58ad667) · [Experts](https://huggingface.co/rzgar/Bernini-R-nvfp4/tree/ac372a94115cb661bf7c0e719cafadff9f77d992)

```sh
bash tianyi/models/bernini_r_lightx2v_4step/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini_r_lightx2v_4step/sample.mp4
python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_lightx2v_4step
```

Run `M001764-bernini-r-lightx2v-seed42-20261123` generated 15 videos on one A100. The launcher received SIGTERM after the runner recorded all 15 outputs. Each video decoded successfully, and the mean over 16 VBench dimensions was **0.6198438551923338**. [Evaluation](../../../evaluation/vbench_t2v/README.md)
