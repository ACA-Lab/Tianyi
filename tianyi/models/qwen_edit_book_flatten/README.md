# Qwen Edit 2509 Book Flatten and Crop

The scored run used three 40 GB A100s. Accelerate places whole transformer blocks with memory budgets of 12 GiB, 16 GiB and 16 GiB. The first GPU hosts the text encoder, VAE and fixture-seeded generator. Both BF16 LoRAs have weight 1.0. The 1,680 book tensor names use the Qwen transformer namespace. The four-step Lightning weights are converted by the native Diffusers loader. [Book adapter](https://huggingface.co/tarn59/book_flatten_and_crop_qwen_image_edit_2509/tree/535ab6cf275c41b544253757e9a7e404615eb024) · [Lightning adapter](https://huggingface.co/Osrivers/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors/tree/f5f9b8e9e492f4168e3f51fc03f5298ed81ffa74)

Example input · [page.png](page.png)

```sh
GPU_ID=0,1,2 bash tianyi/models/qwen_edit_book_flatten/run.sh \
  --image /workspace/tianyi/models/qwen_edit_book_flatten/page.png \
  --prompt 'Flatten and crop the page. Preserve the layout.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
GPU_ID=0,1,2 python3 evaluation/imgedit/evaluate.py --model qwen_edit_book_flatten
```

The benchmark passes each complete RGB source as a one-element image list. The model prepends `flatten and crop the book image, remove the middle crease, zoom in` to the original instruction and samples four steps at 1280 × 864, true CFG 1. The judge reads the original instruction. The run used Diffusers 0.39.0 and Transformers 4.57.1. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Archived run `M002005-edit-21` generated and scored all 50 images. Its ImgEdit Judge mean was **3.82/5 (0.764)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
