# Unsloth Qwen-Image-Edit-2511 Q4_K_M on MLU590

[Unsloth Qwen-Image-Edit-2511 Q4_K_M](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/0d33d9692b4b26212297240d87b0d4719aa4fd06) edits an image from a text instruction. The [A100 workflow](../../../models/unsloth_qwen_image_edit_2511_gguf/workflow.json) runs 40 Euler steps with the simple schedule and CFG 4. The workflow scales the input to one megapixel and keeps its aspect ratio.

## Inference

Run from the repository root with an input image in `outputs/`. The launcher downloads the GGUF weights, text encoder and VAE from the [pinned Hugging Face repositories](../../../models/unsloth_qwen_image_edit_2511_gguf/config.json).

```sh
bash tianyi/platforms/MLU_590/unsloth_qwen_image_edit_2511_gguf/run.sh \
    --image /outputs/source.jpg --prompt 'Change the blue coat to red' --seed 42 --output /outputs/edit.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_qwen_image_edit_2511_gguf
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 source images, instructions and seeds 42–91 as the A100 run. The evaluator scores each edit with ImgEdit Judge.
