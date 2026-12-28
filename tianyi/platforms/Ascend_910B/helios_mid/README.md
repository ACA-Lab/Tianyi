# Helios-Mid on Ascend 910B

[Helios-Mid](https://huggingface.co/BestWishYsh/Helios-Mid) generates 33 frames at 448 × 256 and 16 fps. It takes two denoising steps at each of three resolutions.

```bash
bash tianyi/platforms/Ascend_910B/helios_mid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model helios_mid
```

[VBench](../../../../evaluation/vbench_t2v/) uses 15 prompts. The seed fixes the initial latents. Both upsampling stages draw fresh block noise from the device, so repeated runs can differ.
