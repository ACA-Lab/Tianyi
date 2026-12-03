# UnfilteredAI NSFW-GEN Anime

The A100 run used the repository's SDXL pipeline components for 512 × 512 generation with FP16 denoising, 50 Euler ancestral steps, guidance 7.5 and a CPU noise generator. The bundled VAE decodes in FP32. [Checkpoint](https://huggingface.co/UnfilteredAI/NSFW-GEN-ANIME/tree/f87144a121504f9596f84ec83feb3bff3acd1f8a)

```sh
bash tianyi/models/unfilteredai_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_anime/bench.png
python3 evaluation/geneval/evaluate.py --model unfilteredai_anime
```

GenEval accepted 77 of 80 single-object images and 13 of 20 two-object images. The category mean was **0.80625**. The 100 image hashes match the archived UnfilteredAI NSFW-gen run, which uses the same pipeline components. [Evaluation](../../../evaluation/geneval)
