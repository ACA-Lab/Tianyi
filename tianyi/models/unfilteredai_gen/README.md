# UnfilteredAI NSFW-gen

The A100 run loaded the original SDXL components individually. It used the FP16 UNet and VAE checkpoint variants with FP32 VAE decoding, 50 Euler ancestral steps, guidance 7.5, 512 × 512 output and CPU-seeded noise. [Checkpoint](https://huggingface.co/UnfilteredAI/NSFW-gen/tree/0fa8176a9e6a313a17c7f76ebf6a41b85a95fd55)

```sh
bash tianyi/models/unfilteredai_gen/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_gen/bench.png
python3 evaluation/geneval/evaluate.py --model unfilteredai_gen
```

The category mean on the 100 object-generation prompts was **0.80625**. The archived image hashes match the NSFW-GEN Anime run with the same component weights. [Evaluation](../../../evaluation/geneval)
