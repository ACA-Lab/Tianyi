# Bria FIBO Edit RMBG

M000263 removes an image background. The author pipeline uses a fixed instruction to predict a grayscale alpha matte. The adapter retains the input RGB pixels, resizes the matte to the source dimensions and writes the combined RGBA foreground as a PNG. It also saves the unaltered pipeline output under `alpha_mattes/`. The model uses BF16, model CPU offload, 10 steps and guidance 1 on one A100. [Model and license](https://huggingface.co/briaai/Fibo-Edit-RMBG) · [Frozen ModelScope files](https://modelscope.cn/models/briaai/Fibo-Edit-RMBG/files?Revision=7587a2775b0763cead161cba02a2c2708d2b0d86)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/fibo_edit_rmbg/run.sh \
  --image /workspace/tianyi/models/fibo_edit_rmbg/portrait.jpg \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model fibo_edit_rmbg
```

The formal run generated all 50 foregrounds with the author's matte instruction and CUDA seeds 42–91. The judge used each original benchmark edit instruction when scoring its foreground. This gives a mean of **1.93/5 = 0.386** for the benchmark's diverse edits. Five judge responses violated the rubric's score-order rule and remained in the reported mean. [Evaluation protocol](../../../evaluation/imgedit/README.md)
