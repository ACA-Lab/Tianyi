# LingBot World Fast

The launcher downloads the Fast transformer and the Base Cam text encoder, tokenizer and VAE from Hugging Face. The archived run used four A100s with DiT FSDP, Ulysses sequence parallelism and CPU offload. The model generated 81 frames at 16 fps in four denoising steps, with the optional camera input omitted. [Author implementation](https://github.com/Robbyant/lingbot-world)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_world_fast/run.sh --image /workspace/tianyi/models/lingbot_world_fast/source.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/lingbot-fast.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_fast
```

The archived VBench I2V score was **0.7738779083639603** over 15 frozen image and prompt pairs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
