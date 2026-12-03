# UnfilteredAI NSFW-gen v2.1

The A100 run used the repository's SDXL pipeline components for 512 × 512 generation with FP16 denoising, 50 Euler ancestral steps, guidance 7.5 and a CPU noise generator. The bundled VAE decodes in FP16. [Checkpoint](https://huggingface.co/UnfilteredAI/NSFW-gen-v2.1/tree/6bbc1249ddd56ad06f729399b54f121c48311919)

```sh
bash tianyi/models/unfilteredai_gen_v2_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_gen_v2_1/bench.png
python3 evaluation/geneval/evaluate.py --model unfilteredai_gen_v2_1
```

GenEval accepted 77 of 80 single-object images and 13 of 20 two-object images. The category mean was **0.80625**. The Anime v2, Gen v2 and Gen v2.1 archives share the same pipeline component weights and all 100 image hashes. [Evaluation](../../../evaluation/geneval)
