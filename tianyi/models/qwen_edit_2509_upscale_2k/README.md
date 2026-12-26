# Qwen Edit 2509 Upscale2K

The runner loads the 2509 base with `QwenImageEditPipeline`, casts the pipeline to BF16, activates the adapter at its native scale and enables sequential CPU offload. It passes the complete RGB source and original edit instruction to the pipeline with a CPU seed, 50 steps and true CFG 4. The pipeline chooses the output size from each source.

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/qwen_edit_2509_upscale_2k/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_upscale_2k/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2509_upscale_2k
```

The scored environment used one A100, Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Adapter revision](https://huggingface.co/starsfriday/Qwen-Image-Edit-2509-Upscale2K/tree/d4f6074ae8cb7dada08ceaac3e5ef59110c1c0a5)

The [ImgEdit evaluation](../../../evaluation/imgedit/README.md) scored **0.598** across 50 distinct source images with seeds 42–91. The earlier run `M001954-edit-17` scored **0.404** after reusing the first source image for all 50 instructions.
