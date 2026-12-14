# QuantStack Qwen-Image-Edit Q6_K on MLU590

[QuantStack Qwen-Image-Edit Q6_K](https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF/tree/acab6f9f09973bc8a128a1e04e809acb65784e1c) edits an image from a text instruction. The [A100 workflow](../../../models/quantstack_qwen_image_edit_gguf/workflow.json) runs 20 Euler steps with the simple schedule and CFG 4. The workflow generates a 1024 × 1024 image.

## Inference

Run from the repository root with an input image in `outputs/`. The launcher downloads the GGUF weights, text encoder and VAE from the [pinned Hugging Face repositories](../../../models/quantstack_qwen_image_edit_gguf/config.json).

```sh
bash tianyi/platforms/MLU_590/quantstack_qwen_image_edit_gguf/run.sh \
    --image /outputs/source.jpg --prompt 'Change the blue coat to red' --seed 42 --output /outputs/edit.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model quantstack_qwen_image_edit_gguf
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 source images, instructions and seeds 42–91 as the A100 run. The evaluator scores each edit with ImgEdit Judge.
