# QuantStack Qwen-Image-Edit-2509 Q6_K on MLU590

[QuantStack Qwen-Image-Edit-2509 Q6_K](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF/tree/84a3006979126011422eeeefe0c9485ddf431ef5) edits an image from a text instruction. The [A100 workflow](../../../models/quantstack_qwen_image_edit_2509_gguf/workflow.json) runs 40 Euler steps with the simple schedule and CFG 4. The workflow generates a 1024 × 1024 image.

## Inference

The launcher downloads the GGUF weights, text encoder and VAE from the [pinned Hugging Face repositories](../../../models/quantstack_qwen_image_edit_2509_gguf/config.json).

Example input · [castle.jpg](../../../models/quantstack_qwen_image_edit_2509_gguf/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/quantstack_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model quantstack_qwen_image_edit_2509_gguf
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 source images, instructions and seeds 42–91 as the A100 run. The evaluator scores each edit with ImgEdit Judge.
