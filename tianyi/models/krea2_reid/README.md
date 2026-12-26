# Krea 2 ReID Reference

M002306 uses the Krea 2 Turbo checkpoint, the author's reid LoRA at scale 1 and its pinned Apache-2.0 community pipeline. Access to the base model requires accepting the Krea 2 license. [Adapter and pipeline](https://huggingface.co/yijunwang2/krea2-reid/tree/121fb0183944f1befeb712d92e9ca07d0e282088) · [Base model](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/krea2_reid/run.sh \
  --image /workspace/tianyi/models/krea2_reid/portrait.jpg \
  --prompt 'Give the subject a blue jacket.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model krea2_reid
```

The author's ReID pipeline passes the EXIF-oriented RGB image to its visual-language processor, enables reference tokens in the prompt and returns a 512 × 512 result. The one-A100 run used eight steps, guidance 0, a 147,456-pixel reference budget, CPU seeds 42–91 and disabled KV caching.

Run `M002306-edit-39` scored 50 edits. The ImgEdit Judge mean was **2.89/5 = 0.578**, including 14 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
