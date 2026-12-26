# MIT HAN Lab SVDQuant FLUX.1 Fill

M001283 loads the original two-file INT4 checkpoint with Nunchaku 1.0.1's directory loader and the BF16 FLUX.1 Fill base. Accept the base model's Hugging Face terms before downloading it. [Transformer](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-fill-dev/tree/e331143be73c40573ae227a4fac14105a3dfd6c7) · [Base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/mit_svdq_int4_flux_fill/run.sh \
  --image /workspace/tianyi/models/mit_svdq_int4_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model mit_svdq_int4_flux_fill
```

Run `M001283-edit-43` used one A100, a full-white mask at each RGB source's original size, and a 1024 × 1024 output. Sampling used 20 steps, guidance 30, a 512-token limit and CUDA seeds 42–91. The ImgEdit Judge mean over all 50 edits was **2.27/5 = 0.454**, including seven responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
