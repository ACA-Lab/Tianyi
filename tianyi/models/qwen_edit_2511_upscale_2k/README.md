# Qwen Edit 2511 Upscale2K

The archived runner loads the 2511 base with `QwenImageEditPipeline`, casts the pipeline to BF16, activates the adapter at its native scale and enables sequential CPU offload. It passes the complete RGB source and original edit instruction to the pipeline with a CPU seed, 50 steps and true CFG 4. The pipeline chooses the output size from each source. All 50 archived images measure 1024 × 1024.

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/qwen_edit_2511_upscale_2k/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_upscale_2k/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_upscale_2k
```

The scored environment used one A100, Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [Adapter revision](https://huggingface.co/starsfriday/Qwen-Image-Edit-2511-Upscale2K/tree/129c6cc77643fd55e59902f2e9363912b638ad26)

Archived run `M001955-edit-09` generated and scored 50 images. Its ImgEdit Judge mean was **1.85/5 (0.370)**. The 4 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
