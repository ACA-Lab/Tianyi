# OneReward Fill on MLU590

OneReward edits an image with the author's mask-guided FLUX Fill pipeline.
The benchmark uses an all-white mask, BF16 weights, 50 steps, guidance 1,
and true CFG 4 at 1024 × 1024. Idle components are kept in CPU memory while
the active model runs on MLU. Set up Hugging Face access to FLUX.1 Fill before
running.
[OneReward weights](https://huggingface.co/bytedance-research/OneReward/tree/13f35c0ddf9a9fe24a19c19be1a5f5845791e974) · [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

Example input · [castle.jpg](../../../models/onereward/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/onereward/run.sh \
  --image /workspace/tianyi/models/onereward/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator downloads the 50 ImgEdit inputs, runs inference, and scores
the resulting images with ImgEdit Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model onereward
```
