# ovedrive/Qwen-Image-Edit-2509-4bit

The publisher's checkpoint supplies the packed NF4 transformer and Qwen2.5-VL encoder, the VAE and the QwenImageEditPlusPipeline pipeline configuration. The scored run used model CPU offload, BF16 for non-quantized floating-point components, Diffusers 0.39.0, Transformers 4.57.1 and bitsandbytes 0.45.5. The original RGB image and prompt are passed to the pipeline with 20 denoising steps, true CFG 4, a single-space negative prompt and CPU-seeded noise. [Checkpoint](https://huggingface.co/ovedrive/Qwen-Image-Edit-2509-4bit/tree/e5f81ff19f4185ccbb9221fce851dabeb2c69e3c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/ovedrive_qwen_edit_2509_nf4/run.sh \
  --image /workspace/tianyi/models/ovedrive_qwen_edit_2509_nf4/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model ovedrive_qwen_edit_2509_nf4
```

Run `M001505-edit-23` scored 50 edits on one A100. The ImgEdit Judge mean was **4.04/5 (0.808)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
