# Wan 2.2 ScatMaster V2 T2V on MetaX C500

ScatMaster V2 applies two LoRAs to Wan 2.2's high-noise and low-noise experts.
The shared A100 pipeline uses BF16, 8 UniPC steps, guidance 5 and flow shift
4. It generates 81 frames at 832 × 480 and 16 fps with a CPU seed generator.
[Wan 2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) ·
[ScatMaster V2 LoRAs](https://huggingface.co/obsxrver/wan2.2-t2v-scat)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan22_scat_t2v/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

VBench T2V uses the same 15 prompts and seeds 42–56 as A100. The evaluator
reports the average across 16 dimensions for the frozen subset. On that
subset, C500 scored 0.70659 and A100 scored 0.69246.
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_scat_t2v
```
