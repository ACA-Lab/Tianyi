# FLUX.2 [dev]

Use a Hugging Face account with access to the gated checkpoint. The scored BF16 pipeline edits each original RGB source at its native output geometry, with sequential CPU offload, 50 steps, guidance 4 and a seeded CUDA generator. The prompt encoder uses layers 10, 20 and 30 with a 512-token limit. Caption upsampling is disabled. [Model and access terms](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_dev/run.sh \
  --image /workspace/tianyi/models/flux2_dev/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_dev
```

The archived Pixtral tokenizer template has one extra trailing newline. The loader restores it and constructs the image processor from the recorded settings in `config.json`. The model weights, scheduler, tokenizer vocabulary and component configs use the pinned Hub revision.

Run `M000229-edit-02` scored all 50 images on one A100. The ImgEdit Judge mean was **3.87/5 (0.774)**. Fourteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
