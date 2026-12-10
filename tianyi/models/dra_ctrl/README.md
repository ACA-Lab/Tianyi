# DRA-Ctrl

The style-transfer route takes a reference image, a description of the reference,
and an edit instruction. It uses the author's 512 × 512 pipeline with 50 steps,
guidance scale 6, and BF16 CPU offload on one A100. The launcher downloads both
HunyuanVideo-I2V and the style-transfer LoRA from Hugging Face.

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/dra_ctrl/run.sh --image /workspace/tianyi/models/dra_ctrl/source.jpg \
    --source-description "A stone castle on a rocky hill." \
    --prompt "Render the scene in claymation style." --output outputs/edit.png
python3 -m evaluation.imgedit.evaluate --model dra_ctrl
```

The archived `M001042-edit-13` run scored **2.31 / 5 = 0.462** on the fixed
[50-image ImgEdit subset](../../../evaluation/imgedit/README.md). The evaluator
uses the [frozen source descriptions](../../../evaluation/imgedit/source_descriptions/dra_ctrl.json)
alongside the benchmark's original edit instructions.

[Author code](https://github.com/Kunbyte-AI/DRA-Ctrl/tree/9120077dacc1eadd1b95d1eaa5af4f2f5243ae86) · [LoRA](https://huggingface.co/Kunbyte/DRA-Ctrl/tree/0accb2409f5ee79d017c5dc9e9799e30a18a047e)
