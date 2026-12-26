# Step1X-Edit i1258

M001963 uses the author’s native v1.0 generator. It encodes the original RGB image and instruction with Qwen2.5-VL-7B, then edits at size level 1024 with 28 steps and CFG 6. The A100 run used the unquantized BF16 diffusion transformer, CPU offload and FlashAttention. The model selects the output aspect ratio from the reference image. [Author implementation](https://github.com/stepfun-ai/Step1X-Edit/tree/4cca05dfcd6c32dc810d0b4db84c2bf0682a5aeb) · [i1258 and VAE](https://huggingface.co/stepfun-ai/Step1X-Edit/tree/752c0bc28a43f56249f588432a5964f1878c01ff) · [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/step1x_edit_i1258/run.sh \
  --image /workspace/tianyi/models/step1x_edit_i1258/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model step1x_edit_i1258
```

Archived run `M001963-edit-05` scored all 50 ImgEdit outputs with seeds 42–91. Its Judge mean was **3.45/5 = 0.690**. The Judge returned 16 responses that violated the score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
