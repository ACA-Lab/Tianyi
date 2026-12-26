# LTXV Arcane Style on MetaX C500

This LTX-Video LoRA generates clips in the Arcane style. The shared A100 workflow adds `csetiarcane style` to the prompt and generates 41 frames at 768 × 480 and 25 fps with 30 Euler steps and guidance 3. [Published LoRA](https://huggingface.co/Cseti/LTXV-13B-LoRA-Arcane-style-v1/tree/5d5366126b6818c860b2d65e4acba5314aae3728)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/ltxv_arcane_style/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/arcane.mp4
```

The [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds as A100. It scores the 41-frame clips on CPU across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltxv_arcane_style
```
