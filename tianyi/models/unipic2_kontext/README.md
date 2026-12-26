# UniPic-2 SD3.5 Medium Kontext

M001893 uses Skywork’s instruction-based editing pipeline and SD3.5 Medium Kontext transformer. The one-A100 run used BF16, 50 steps and guidance 3.5. The longer edge is resized to 512 pixels and the shorter edge is rounded to a multiple of 32. The configured negative prompt is shared across all requests. [Checkpoint](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B/tree/c64315f7f41eeeb1d564924171f82a2367cbbba0) · [Author implementation](https://github.com/SkyworkAI/UniPic/tree/bcc165499b8fab6a87b97d7c9ba36276bab44564/UniPic-2/unipicv2)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/unipic2_kontext/run.sh \
  --image /workspace/tianyi/models/unipic2_kontext/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model unipic2_kontext
```

The archived ImgEdit-Bench run scored all 50 outputs using seeds 42–91. The judge mean was **3.47/5 = 0.694**, including 19 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
