# LTX-2.3 Cinemagraph LoRA on MLU590

Cinemagraph animates part of a reference image. The two-stage LTX-2.3 graph
uses the Cinemagraph LoRA at strength 3, the distilled LoRA at 0.5, and the
2× latent upscaler. It samples in BF16 with eight steps in the first stage
and three in the second, using the first seed plus one for the second stage.
The launcher downloads the pinned checkpoints from Hugging Face. Set
`HF_TOKEN` after accepting the publisher's access terms.
[Author checkpoint](https://huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Cinemagraph/tree/5221f961e661777132ede7aa25a8750f5f6e5ada)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bear.jpg](../../../models/ltx23_cinemagraph_lora/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx23_cinemagraph_lora/run.sh \
  --image /workspace/tianyi/models/ltx23_cinemagraph_lora/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/clip.mp4
```

The VBench-I2V proxy averages ten dimensions across the 15 fixed pairs.
It scores the silent H.264 clips at 704 × 512, 25 frames and 24 fps.
[Dataset and scoring](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_cinemagraph_lora
```
