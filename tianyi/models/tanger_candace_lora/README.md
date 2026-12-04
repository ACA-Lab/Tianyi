# Tanger Candace v5 LoRA

The launcher downloads the Candace v5 adapter from Hugging Face and its Stable Diffusion 1.5 base from ModelScope. Inference uses FP16 with FP32 VAE decoding on one A100. The GenEval settings use 512 × 512 images, 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. [Adapter collection](https://huggingface.co/Tanger/LoraByTanger/tree/315b748c3f1be300fd32746450db0662f729ae14) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc)

```bash
bash tianyi/models/tanger_candace_lora/run.sh --prompt 'a watercolor of a castle' --output /outputs/castle.png
python3 evaluation/geneval/evaluate.py --model tanger_candace_lora
```

Run `M002003-t2i-13` recorded **0.6375** on GenEval100 for the collection. The separate A100 validation names the Candace file and records its checksum. The GenEval log identifies the collection without recording the selected file.
