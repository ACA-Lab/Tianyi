# FLUX.2 dev bitsandbytes 4-bit

M000502 loads the prequantized FLUX.2 dev checkpoint with BF16 computation and model CPU offload. The single-image reference retains its RGB dimensions. Sampling requests 1024 × 1024 outputs, 50 steps, guidance 4 and CPU seeds 42–91. [Model](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit/tree/c30ad107542e63f222f864a8de510204394fb18a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_dev_bnb_4bit_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_bnb_4bit_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_dev_bnb_4bit_edit
```

Run `M000502-edit-02` generated the 50 outputs. Run `M000502-edit-03` used those same image bytes and the current ImgEdit Judge. Its mean was **3.82/5 = 0.764**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)

The launcher uses the separately recorded A100 model environment with Diffusers 0.36.0, Transformers 4.57.1 and bitsandbytes 0.45.5. The 50-image generation archive identifies the fixed container and Python 3.10.21. Exact imported package versions for that run were not recorded.
