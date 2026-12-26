# LightX2V Qwen Image Edit Causal

This model uses the author’s block-causal transformer and pipeline. The causal release supplies the text encoder, processor, transformer and VAE. The tokenizer comes from the recorded Qwen Image Edit 2511 revision. The BF16 pipeline uses sequential CPU offload on one A100, a CPU generator, four steps, true CFG 1.0 and a single-space negative prompt. It receives one original RGB image and its unchanged instruction. The flow scheduler uses dynamic shifting with base and maximum shifts both equal to ln(3). [Author implementation](https://github.com/ModelTC/Qwen-Image-Edit-Causal/tree/18a63fdc7d13b09a23189fdad162441e88b5c654) · [Causal weights](https://huggingface.co/lightx2v/Qwen-Image-Edit-Causal/tree/b04771c322cb2a8b5ba4a560cfa8feda573b172a) · [Tokenizer](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9/tokenizer)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_edit_causal/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_causal/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_causal
```

Archived run `M001129-edit-05` scored all 50 outputs. Its ImgEdit Judge mean was **3.78/5 (0.756)**, including 13 responses that violated the rubric’s score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
