# Wan2.1 Origami LoRA on MLU590

[Origami](https://huggingface.co/shauray/Origami_WanLora/tree/698ea6952da38438a55112ab51fea0f5a53556bc) gives [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/tree/38ec498cb3208fb688890f8cc7e94ede2cbd7f68) a folded-paper look. The launcher adds `origami,` to each prompt. The [A100 preset](../../../models/wan_origami_lora/config.json) uses 50 UniPC steps, flow shift 5 and guidance 5 to produce 81 frames at 720 × 480 and 16 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads the base model and adapter from Hugging Face. The MLU runs the BF16 transformer and FP32 VAE. The scheduler solves its small coefficient systems on CPU.

```sh
bash tianyi/platforms/MLU_590/wan_origami_lora/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/wan_origami_lora/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos with seeds 42–56 on CPU. The mean across 16 dimensions was **0.734905** on MLU590 and **0.724336** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_origami_lora
```
