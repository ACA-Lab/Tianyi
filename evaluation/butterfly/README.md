# Butterfly distribution evaluation

Generate 100 unconditional images on one accelerator, using seeds 42–141 in ascending order. The reference consists of the 70 test PNGs of *Heliconius erato* and *H. melpomene* from the Natural History Museum collection in the Imageomics release of the Hoyal Cuthill data. The dataset is distributed under CC0. [Frozen dataset](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill/tree/1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c)

```bash
python3 evaluation/clean_fid/evaluate.py --model ffxxxx_butterflies_32
```

On MLU590, use the same model name.

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model ffxxxx_butterflies_32
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```bash
python3 -m evaluation.butterfly.evaluate_MUXIC500
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model ffxxxx_butterflies_32
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model herooooooooo_butterflies_32
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model hongyu_butterflies_32
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model plants_butterflies_128
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model sd_class_butterflies_32
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model tenperformer_butterfly_diffusion
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model whywexist111_butterflies_32
```

The model config records whether the archived evaluation used the original 128 × 128 test PNGs or resized each reference to the generation size using Pillow RGB bicubic interpolation or, for SD Class Butterflies 32, Lanczos. Clean-FID 0.1.35 uses its clean-mode Inception features to compute FID and polynomial KID on CPU. KID uses 100 random subsets of 70 images with the model's recorded NumPy seed. The script saves both metrics to `outputs/<model>/butterfly/metrics.json`. The first run downloads the reference archive and the NVIDIA TorchScript Inception weights into the Hugging Face and Torch caches. [Clean-FID](https://github.com/GaParmar/clean-fid) · [Inception weights](https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt)

Both distances describe a small reference distribution of two species. The archive compared the reference with 1,000 known Smithsonian training images using file and perceptual hashes. The complete training data of every model could not be verified, so the scores do not establish performance on an independent population.
