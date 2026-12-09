# Zeta-Chroma Base DINO Distance on MetaX C500

Zeta-Chroma generates RGB images directly from a text prompt in pixel
space. The shared C500 image downloads the published checkpoint and BF16
Qwen3-4B text encoder from Hugging Face. The workflow generates 1024 × 1024
images with 50 Euler steps, CFG 4, and the simple schedule.
[Model weights](https://huggingface.co/lodestones/Zeta-Chroma/tree/3a76053a0a4ce9b53c8c76739cccf91f69af2910)

```sh
bash tianyi/platforms/MUXI_C500/zeta_chroma_dino_distance/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/) runs the 100
frozen prompts and reports single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zeta_chroma_dino_distance
```
