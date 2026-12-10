# DreamOmni2

DreamOmni2 rewrites an edit instruction with Qwen2.5-VL, then applies the author's editing LoRA to FLUX.1 Kontext. The archived run used one A100, BF16, 30 steps and CFG 3.5. Accept the Kontext terms on Hugging Face and set `HF_TOKEN` for the first download. The published Kontext revision contains the same inference files used by the archived run. [Author source](https://github.com/dvlab-research/DreamOmni2/tree/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5) · [DreamOmni2 weights](https://huggingface.co/xiabs/DreamOmni2/tree/38eb68e8f546bec36680180fd922e61b7112a7e1) · [Kontext base](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/dreamomni2/run.sh --image /workspace/tianyi/models/dreamomni2/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.'
python3 evaluation/imgedit/evaluate.py --model dreamomni2
```

The archived score on Tianyi's fixed 50-image single-turn ImgEdit subset is **0.726** (3.63/5).
