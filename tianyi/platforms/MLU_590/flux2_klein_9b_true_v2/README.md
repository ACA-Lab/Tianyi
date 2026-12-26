# FLUX.2 Klein 9B True V2 on MLU590

True V2 is a fine-tune of FLUX.2 Klein 9B for image editing. The author's ComfyUI workflow uses LCS color anchoring and a sharpness adjustment. It samples in BF16 with DPM++ 2M for 25 steps at CFG 1. [Weights and workflow](https://huggingface.co/wikeeyang/Flux2-Klein-9B-True-V2/tree/9c9fe9880029a4e0c4af5ca7d86e83cdb83eea83)

## Inference

The first card runs the denoiser. The second runs the text encoder and VAE. Set `MLU_CARDS` to select the pair. The first request calibrates the VAE for the LCS nodes.

Example input · [castle.jpg](../../../models/flux2_klein_9b_true_v2/castle.jpg)

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/flux2_klein_9b_true_v2/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_true_v2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/true_v2.png
```

## Evaluation

ImgEdit uses 50 reference images and instructions with the same workflow.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_true_v2
```
