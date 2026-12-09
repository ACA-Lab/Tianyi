# Relighting with real multi-illumination captures

The 50 requests use real photographs from 25 scenes in the MIT Multi-Illumination test split. Each receives a photograph under one illuminant and a grayscale estimate of the desired lighting in the same scene. The fixed prompts name approximate directions derived from the Shedding Light Benchmark probes. The Judge sees the source, grayscale map and generated result. It uses the three-dimension ImgEdit scoring rule and averages the rounded per-image scores before dividing by five. [MIT Multi-Illumination](https://projects.csail.mit.edu/illumination/) · [Shedding Light Benchmark](https://huggingface.co/datasets/JueGiroux/SheddingLightBenchmark) · [Judge and scoring](../imgedit/README.md)

The loader reads the required HDR members from the original MIT ZIP using byte ranges. It applies the archived probe white-balance coefficients and tonemap scales. The target capture divided by the estimated albedo gives RGB shading. The loader converts it to grayscale, normalizes by the frozen 99th percentile and checks the SHA-256 of both generated input PNGs. [MIT HDR archive](https://data.csail.mit.edu/multilum/multi_illumination_test_mip2_exr.zip) · [MIDIntrinsics preprocessing](https://github.com/compphoto/MIDIntrinsics) · [Pinned public albedo archive](https://huggingface.co/anhquancao/StableMTL/blob/32614b8e49c187d2273ccc5e80181b138319965c/midi_test_albedo.zip)

The MIT Multi-Illumination photographs by Lukas Murmann, Michael Gharbi, Miika Aittala and Frédo Durand are distributed under CC BY. The MIDIntrinsics estimated albedos by Chris Careaga and Yağız Aksoy, mirrored by StableMTL, are licensed under CC BY-NC-SA 4.0. The derived illumination maps carry the same non-commercial, share-alike terms. [Photograph authors and terms](https://projects.csail.mit.edu/illumination/) · [Albedo license](https://creativecommons.org/licenses/by-nc-sa/4.0/)

On C500, the same 50 paired inputs scored **0.770** with Qwen Edit 2509 Multi-Angle Lighting. [C500 inference](../../tianyi/platforms/MUXI_C500/qwen_multi_angle_lighting/README.md)

```sh
python3 -m evaluation.mid_relighting.evaluate_MUXIC500 --model qwen_multi_angle_lighting
```
