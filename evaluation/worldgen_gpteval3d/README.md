# WorldGen GPT-Eval3D prompt diagnostic

The evaluator retrieves tournament prompt 70, the cabin example at position 2 of the archived subset, and generates one panorama at seed 44. CLIP ViT-L/14 measures cosine similarity between the image and the exact prompt sent to the adapter, including the trigger word. The archived value was **0.24744777381420135**. This is a one-image diagnostic of text alignment in the panorama stage. [GPT-Eval3D](https://github.com/3DTopia/GPTEval3D) · [CLIP checkpoint](https://huggingface.co/openai/clip-vit-large-patch14)

```sh
bash scripts/run_a100.sh a100-cu124-py310 \
  python -m evaluation.worldgen_gpteval3d.evaluate
```

## MetaX C500

The C500 evaluation uses the same prompt and adapter trigger and runs the same
CLIP checkpoint on the host CPU. With this scorer, C500 scored **0.24392**
and A100 scored **0.24745**.

```sh
python3 -m evaluation.worldgen_gpteval3d.evaluate_MUXIC500 --model worldgen_panorama
```
