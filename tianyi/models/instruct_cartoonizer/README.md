# Instruction-Tuning SD Cartoonizer

Each original source is converted to RGB and resized to 512 × 512. The release uses PyTorch binary component checkpoints. The A100 InstructPix2Pix pipeline uses FP16, the Euler ancestral scheduler, 25 steps, text guidance 7.0, image guidance 1.5 and the fixture's CUDA seed. The scored pipeline disabled the safety checker. [Model revision](https://huggingface.co/instruction-tuning-sd/cartoonizer/tree/94ae1467bb3a3b231cb444ab0acd4295836014f1)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/instruct_cartoonizer/run.sh \
  --image /workspace/tianyi/models/instruct_cartoonizer/castle.jpg \
  --prompt 'Turn the castle into a cartoon.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model instruct_cartoonizer
```

Archived run `M000904-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **2.27/5 (0.454)**. The 8 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
