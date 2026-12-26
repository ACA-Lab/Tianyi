# OmniGen v1

OmniGen appends `<img><|image_1|></img>` to each instruction and receives the corresponding source photograph. The recorded one-A100 route used the authors' Phi-3 image transformer in BF16, the checkpoint's own FP32 VAE, 1024×1024 output, 50 steps, text guidance 2.5 and image guidance 1.6. The native pipeline takes the per-image seed and offloads its key/value cache. [Author implementation](https://github.com/VectorSpaceLab/OmniGen/tree/d4752019ae16741dc3801fd4989432aad4c81a4f) · [Checkpoints](https://huggingface.co/Shitao/OmniGen-v1/tree/58e249c7c7634423c0ba41c34a774af79aa87889)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/omnigen_v1/run.sh \
  --image /workspace/tianyi/models/omnigen_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model omnigen_v1
```

Run `M001856-edit-13` scored all 50 edits with their original, unmodified Judge instructions. Its mean was **3.27/5 (0.654)**. Thirteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
