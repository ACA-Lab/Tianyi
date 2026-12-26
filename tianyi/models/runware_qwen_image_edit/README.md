# Runware Qwen Image Edit

The complete Runware snapshot supplies its own transformer, text encoder, VAE, scheduler, processor and tokenizer. The loader reconstructs the nested text configuration as a Transformers configuration object before loading the BF16 encoder. All 37 inference files match the scored release. [Model revision](https://huggingface.co/Runware/Qwen-Image-Edit/tree/0b71959872ea3bf4d106c578b7c480ebb133dba7)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/runware_qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/runware_qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model runware_qwen_image_edit
```

The original RGB input and instruction are passed to the pipeline with 50 steps, true CFG 4 and a fixture-seeded CUDA generator. The single-A100 run used sequential CPU offload, Diffusers 0.36.0 and Transformers 4.51.3.

Archived run `M001761-edit-09` generated and scored 50 images. Its ImgEdit Judge mean was **3.77/5 (0.754)**. The 17 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
