# Mochi 1 Transformer 42

The 42-layer denoiser uses its released BF16 weights with the FastMochi text encoder, VAE and scheduler. The A100 run used CPU offload and VAE tiling. The evaluation used 64 steps, guidance 4.5 and 848 × 480 video at 30 fps. [Checkpoint](https://huggingface.co/NimVideo/mochi-1-transformer-42/tree/91c1e1cdeb2c3975f77e3f596df6a709363dbc63) · [Base model](https://huggingface.co/FastVideo/FastMochi-diffusers/tree/92d7fc43102e9ba52d47d49fbab23e79a0d7fdfa)

```sh
bash tianyi/models/mochi_1_transformer_42/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi_1_transformer_42/sample.mp4
```

Run `M001347-t2v-01` produced 15 decodable videos of 85 frames each. Its mean over the 16 VBench dimensions was **0.600936**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model mochi_1_transformer_42
```
