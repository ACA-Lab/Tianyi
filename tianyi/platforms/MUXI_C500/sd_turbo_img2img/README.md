# SD-Turbo image-to-image on MetaX C500

[SD-Turbo](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2)
edits an image from a text instruction. Both platforms download the same FP16
checkpoint, resize the source to 512 × 512 and request two Euler steps with
strength 0.5 and guidance 0. C500 encodes the instruction on the CPU in FP32
and passes the embeddings to the denoiser in FP16. A100 uses FP16 for both.

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/sd_turbo_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sd_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sd_turbo_img2img
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) compares 50 edits
with their source images and instructions. With seeds 42–91, the normalized
Judge score was **0.530** on C500 and **0.546** on A100.
