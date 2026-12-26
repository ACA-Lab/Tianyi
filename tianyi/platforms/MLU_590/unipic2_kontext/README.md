# UniPic-2 SD3.5 Medium Kontext on MLU590

[UniPic-2 Kontext](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B) edits
an image using a text instruction. The runner downloads the fixed Hugging Face
checkpoint and resizes the long edge to 512 pixels. It uses BF16, 50 FlowMatch
Euler steps, and guidance 3.5, as on A100.

Build the shared MLU590 image and run inference from the repository root.

Example input · [castle.jpg](../../../models/unipic2_kontext/castle.jpg)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/unipic2_kontext/run.sh \
  --image /workspace/tianyi/models/unipic2_kontext/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/unipic2.png
```

The ImgEdit evaluator downloads the benchmark inputs and scores the 50 edits
with the shared judge.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model unipic2_kontext
```
