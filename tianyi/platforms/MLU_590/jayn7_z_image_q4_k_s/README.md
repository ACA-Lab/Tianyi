# Z-Image Q4_K_S on MLU590

This is jayn7's GGUF release of Tongyi's Z-Image text-to-image model. The runner downloads the Q4_K_S checkpoint, Qwen3-4B text encoder, and VAE from pinned Hugging Face revisions. It uses the same ComfyUI graph as A100 with a 1024 × 1024 canvas, 25 res_multistep steps, the simple scheduler, and CFG 4. The MLU run used ComfyUI's high-VRAM mode. [Checkpoint](https://huggingface.co/jayn7/Z-Image-GGUF/tree/a40d12f9689f5eabfccde9a84cfd51fce584dd5f)

```sh
bash tianyi/platforms/MLU_590/jayn7_z_image_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jayn7_z_image_q4_k_s/bench.png
```

The GenEval entry generates 100 images and passes them to the shared CPU scorer. The archived MLU590 score was **0.91875**, compared with **0.92500** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model jayn7_z_image_q4_k_s
```
