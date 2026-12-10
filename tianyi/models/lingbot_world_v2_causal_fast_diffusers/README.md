# LingBot World V2 14B Causal Fast Diffusers

The launcher downloads the Diffusers transformer shards and the publisher's native T5, tokenizer and VAE files. The archived run used the native causal-fast pipeline with four A100s, DiT FSDP and the first 61 frames of Example 03 at 16 fps. The archive verifies that the native T5 and VAE tensors match their Diffusers equivalents. [Checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_world_v2_causal_fast_diffusers/run.sh --image /workspace/tianyi/models/lingbot_world_v2_causal_fast_diffusers/source.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/lingbot-v2-diffusers.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_v2_causal_fast_diffusers
```

The archived 15-pair nine-dimension proxy score was **0.87080901345346**. Camera motion is excluded because Example 03 turns opposite to the frozen left-pan labels. The run log records loading this checkpoint's eight transformer shards and the hashes of all 15 outputs. Those hashes also match the M001744 archive. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
