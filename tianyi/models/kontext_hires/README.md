# Kontext HiRes

The original input is fitted to 512 × 512 with Lanczos resampling before editing. The BF16 Kontext pipeline enables model CPU offload before loading the HiRes adapter. The scored run used four CPU threads, 20 steps, guidance 3.5, a maximum area of 262144, disabled automatic resizing and a CUDA generator. The Judge receives the original instruction. [Adapter revision](https://huggingface.co/chflame163/kontext_hires/tree/ecd382dba227d813105889c7a4ec9d628360b226) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kontext_hires/run.sh \
  --image /workspace/tianyi/models/kontext_hires/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kontext_hires
```

Archived run `M000347-edit-08` scored 50 images on one A100. The ImgEdit Judge mean was **2.96/5 (0.592)**. The 19 responses that violated the rubric’s ordering constraint retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
