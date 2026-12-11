# CyberRealistic V6 on MLU590

CyberRealistic V6 is a Stable Diffusion 1.5 checkpoint for photorealistic images. Both platforms use the V6 FP16 checkpoint, the CLIP encoder used in the archived run, and the same 512×512, 50-step PNDM configuration with guidance 7.5. Noise is seeded on the CPU. [Checkpoint](https://huggingface.co/cyberdelia/CyberRealistic/tree/99827f96edd717dacb28c68560680c201c55df05) · [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

```bash
bash tianyi/platforms/MLU_590/cyberrealistic_v6/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberrealistic_v6/bench.png
```

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model cyberrealistic_v6
```

The evaluation uses the original 100 GenEval prompts and the shared CPU judge. [Evaluation protocol](../../../../evaluation/geneval/README.md)
