# DeepGen 1.0 image editing

The scored run used DeepGen's author-published Diffusers conversion. It loads the VLM, connector, transformer and VAE in BF16 on one A100. The pipeline receives the original RGB image and instruction, applies the recorded per-image seed and generates at 512 × 512 with 50 steps, guidance 4 and SDPA. The image includes three compatibility changes for Transformers 5.8.1. They supply image token types for rotary position IDs, select the wrapped language model and read the vision encoder’s pooled embeddings. [DeepGen 1.0](https://huggingface.co/deepgenteam/DeepGen-1.0/tree/b746f077c0b1b3128cd075cfa886edc4ea222827) · [Scored conversion and author pipeline](https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers/tree/85c2ed257b9406d8531965c68e140dc7fdb81382)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/deepgen_image_edit/run.sh \
  --image /workspace/tianyi/models/deepgen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model deepgen_image_edit
```

Archived run `M000479-edit-09` scored all 50 outputs. Its ImgEdit Judge mean was **3.17/5 (0.634)**, including 11 responses that violated the Judge’s score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
