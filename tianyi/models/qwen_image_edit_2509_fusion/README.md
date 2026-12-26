# dx8152 Qwen-Image-Edit-2509-Fusion

The FP8 Qwen 2509 base loads Lightning V1.1 and the fusion adapter, each at strength 1. The workflow refers to the fusion weights by their public filename. Euler takes eight steps with CFG 1, AuraFlow shift 3 and CPU-seeded noise. The generic evaluation supplies a single RGB source and its original instruction to the workflow. [Model](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Fusion/tree/d93a7ff71904f71fe6d9f1a5784f6643b76f8e66) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/qwen_image_edit_2509_fusion/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509_fusion/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_2509_fusion
```

Run `M000550-edit-02` scored 50 edits with two A100s visible to ComfyUI. The ImgEdit Judge mean was **3.67/5 (0.734)**. The 17 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
