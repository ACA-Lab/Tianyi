# VINCIE-3B

M000286 starts the author’s one-process distributed generator for each edit. The 3B diffusion transformer runs in BF16 on one A100 with the bundled 14B text encoder and VAE. The generator preserves the source aspect ratio using its resolution-256 area target and divisibility crop, with 50 steps and CFG 7.5. The A100 normalization implementation uses PyTorch RMSNorm and LayerNorm. [VINCIE source](https://github.com/ByteDance-Seed/VINCIE/tree/c2f7ea1ef4ad8aaa3f02fd1bb2958c5e5bd5645b) · [Diffusion, VAE and text-encoder weights](https://huggingface.co/ByteDance-Seed/VINCIE-3B/tree/1ebf63de1f0eefbe4555efe34a730fd3ade3d56c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/vincie_3b/run.sh \
  --image /workspace/tianyi/models/vincie_3b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model vincie_3b
```

Run `M000286-edit-14` scored the 50 preserved outputs from `M000286-edit-13` against the original image and instruction for each seed from 42 through 91. Its ImgEdit Judge mean was **3.34/5 = 0.668**, including 15 responses that violated the Judge’s score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
