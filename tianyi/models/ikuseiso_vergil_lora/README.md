# ikuseiso Vergil LoRA

The A100 validation used the Vergil adapter from ikuseiso's LoRA collection and the ModelScope release of Stable Diffusion 1.5. The GenEval settings use one A100, 512 × 512 outputs, 50 PNDM steps, guidance scale 7.5, FP16 denoising and FP32 VAE decoding. [Adapter collection](https://huggingface.co/ikuseiso/Personal_Lora_collections/tree/3bb101f288339ad7b39c36e5f30833c2107d58ca) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc)

```bash
bash tianyi/models/ikuseiso_vergil_lora/run.sh --prompt 'a watercolor of a castle' --output /outputs/castle.png
python3 evaluation/geneval/evaluate.py --model ikuseiso_vergil_lora
```

Run `M000888-t2i-13` recorded **0.625** on GenEval100 for the collection. The separate A100 validation recorded the Vergil file and its checksum. The GenEval log identifies the collection without recording the selected file.
