# Qwen Edit 2509 Upscale2K

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2509_upscale_2k
```

The archived runner loads the 2509 base with `QwenImageEditPipeline`, casts the pipeline to BF16, activates the adapter at its native scale and enables sequential CPU offload. It passes the complete RGB source and original edit instruction to the pipeline with a CPU seed, 50 steps and true CFG 4. The pipeline chooses the output size from each source. All 50 archived images measure 1024 × 1024.

The scored environment used one A100, Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Adapter revision](https://huggingface.co/starsfriday/Qwen-Image-Edit-2509-Upscale2K/tree/d4f6074ae8cb7dada08ceaac3e5ef59110c1c0a5)

Archived run `M001954-edit-17` generated and scored 50 images. Its ImgEdit Judge mean was **2.02/5 (0.404)**. The 7 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
