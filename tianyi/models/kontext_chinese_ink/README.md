# Kontext Chinese Ink

The measured checkpoint is the Chinese Ink adapter from the Kontext Style LoRAs collection. The BF16 FLUX.1 Kontext pipeline enables model CPU offload, loads the adapter at weight 1 and receives the original instruction. Each RGB source is fitted to 1024 × 1024 with Lanczos resampling. The run used 24 steps, guidance 3.5, a CUDA generator and disabled automatic input resizing. [Adapter revision](https://huggingface.co/Owen777/Kontext-Style-Loras/blob/c5ea0f0496e6bb8ddb23715b2c77ce9c171f14b2/Chinese_Ink_lora_weights.safetensors) · [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) · [Scored pipeline source](https://github.com/huggingface/diffusers/blob/1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458/src/diffusers/pipelines/flux/pipeline_flux_kontext.py)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kontext_chinese_ink/run.sh \
  --image /workspace/tianyi/models/kontext_chinese_ink/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kontext_chinese_ink
```

Run `M001512-edit-06` scored 50 images on one A100. The ImgEdit Judge mean was **3.62/5 (0.724)**. Fifteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
