# Qwen-Image-Edit-2511-FP8

This image-editing model pairs the 1038lab FP8 transformer with the tokenizer, text encoder, processor, scheduler and VAE from Qwen-Image-Edit-2511. Inference uses bfloat16 and sequential CPU offload on one A100. The archived configuration uses 40 steps, 512 × 512 images, true CFG 4.0, guidance scale 1.0 and a CPU generator. The checkpoints and revisions are in [config.json](config.json).

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen_image_edit_2511_fp8/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511_fp8/castle.jpg --prompt 'Turn the picture into a clay sculpture.' \
  --seed 42 --output /outputs/edited.png
```

Place the source image in the repository root for this example. The launcher downloads the model files on first use. The target transformer is 20.43 GB. It shares the base model's configuration and uses four text-encoder shards totaling 16.58 GB. [FP8 checkpoint](https://huggingface.co/1038lab/Qwen-Image-Edit-2511-FP8/tree/f0487a2fd231fbf91b5267650cde228aeb4441b4) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

The archived 50-image ImgEdit Judge mean was **2.97/5 (0.594)**. Thirteen responses violated the requested dimension ordering and their raw ratings were retained. [Evaluation protocol](../../../evaluation/imgedit/README.md)
