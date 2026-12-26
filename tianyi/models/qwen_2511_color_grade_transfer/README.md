# QIE-2511 Color Grade Transfer

The BF16 Qwen-Image-Edit-2511 pipeline uses sequential CPU offload and the four-step Lightning and color-grade adapters, each at weight 1. It resizes each source to a multiple of 16 with a maximum side of 1328, then chooses an output close to one megapixel at the first image’s aspect ratio. The scored renders were 1376 × 768, with four steps, true CFG 1 and CUDA noise. [Model weights](https://huggingface.co/ovi054/QIE-2511-Color-Grade-Transfer-LoRA/tree/e968328dd2a7038d1d2f6d503e66326eae1e1df5) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/tree/d74eba145674fd7e31b949324e148e21e7118abd)

Example inputs · [castle.jpg](castle.jpg) · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/qwen_2511_color_grade_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2511_color_grade_transfer/castle.jpg \
          /workspace/tianyi/models/qwen_2511_color_grade_transfer/warm-studio.jpg \
  --prompt 'Transfer only the color grading from image 2 to image 1.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.pst50.evaluate --model qwen_2511_color_grade_transfer
```

Run `M001510-edit-14` used one A100-SXM4-40GB and 50 PST50 content/reference pairs, with seeds 42–91. Each request used the instruction “Transfer ONLY the color grading from Image 2 onto Image 1” and the Judge saw the original content image, the reference and the generated result in that order. The mean was **3.93/5 (0.786)**. 3 responses violated the Judge’s dimension-order instruction and were retained in the published mean. [PST50 evaluation](../../../evaluation/pst50/README.md)
