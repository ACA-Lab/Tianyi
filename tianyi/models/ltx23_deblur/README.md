# LTX-2.3 IC-LoRA Deblur

Restore a sequence of 33 blurred 576 × 320 PNG frames at 24 fps on one A100. The inference command downloads the LTX-2.3 base, both LoRAs and the text encoder. [Deblur weights](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Deblur/tree/a71618270729530aa7968d232965bdbc99fb6577)

Example input · [blurred-frames](blurred-frames/)

```sh
bash tianyi/models/ltx23_deblur/run.sh --guides /workspace/tianyi/models/ltx23_deblur/blurred-frames \
    --prompt "Remove spatial defocus while preserving the shot and motion." \
    --output /outputs/deblurred.mp4
```

```sh
python3 evaluation/bbb_deblur/evaluate.py
```

This diagnostic applies synthetic spatial defocus to five excerpts from *Big Buck Bunny*. The archived mean was **28.65798 dB RGB PSNR / 0.865068 SSIM** for the restored clips and **29.06469 dB / 0.887664** for the blurred guides. Temporal and content drift in clips 1 and 3 affect the frame-paired scores. [Blender Foundation source, CC BY 3.0](https://download.blender.org/demo/movies/BBB/)
