# OmniGen v1 on Ascend 910B

[OmniGen v1](https://huggingface.co/Shitao/OmniGen-v1) uses its bundled VAE and edits one image at 1024 × 1024 in 50 steps. Put the source image in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/omnigen_v1/run.sh --image /outputs/castle.jpg --prompt 'Turn the castle into a watercolor painting.' --output /outputs/watercolor.png
```

On the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions, the Judge scored 3.11/5 on 910B and 3.27/5 on A100. Both means include all 50 responses.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model omnigen_v1
```
