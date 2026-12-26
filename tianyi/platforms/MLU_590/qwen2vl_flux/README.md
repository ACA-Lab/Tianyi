# Qwen2VL-Flux on MLU590

Qwen2-VL encodes a reference image for FLUX to edit according to a text prompt.
The [variation pipeline](https://github.com/erwold/qwen2vl-flux/tree/57e049024e9924f9295624c7001d32ce18c4db96)
generates one 1024 × 1024 image in BF16 with 28 denoising steps and guidance
3.5. Each encoder runs on the MLU, then returns to CPU memory.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Request access to the [weights](https://huggingface.co/Djrango/Qwen2vl-Flux/tree/bfd2c8ee3cf808bb62ab6a42c729453c07db9cca)
and export `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/qwen2vl_flux/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen2vl_flux/run.sh \
  --image /workspace/tianyi/models/qwen2vl_flux/castle.jpg \
  --prompt 'Render the scene in claymation style.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

ImgEdit downloads 50 image and instruction pairs. It generates edits with
seeds 42–91 and runs the original ImgEdit Judge on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen2vl_flux
```

Results go to `outputs/qwen2vl_flux/imgedit50-mlu590/`.
