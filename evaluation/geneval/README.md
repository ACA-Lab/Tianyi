# GenEval100

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix
```

This command reproduces the A100 evaluation from the repository root. By default it reads the first 100 prompts of the 553-prompt GenEval release in file order. A model can specify its archived row indices in its configuration. The runner generates one image per prompt on a single GPU. Seed `42 + index` gives seeds 42–141. The default subset contains 80 single-object and 20 two-object requests. The Docker build fetches the official dataset and evaluator at the same revision. [GenEval · 2023](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)

The evaluator sends the full batch to the model's inference script, then runs the official Mask2Former and OpenCLIP evaluator in its scoring image. The overall score is the unweighted mean of the accuracy in each represented category. HighRiseMixV2 scored `(77/80 + 8/20) / 2 = 0.68125` in the November 7 direct run. [HighRiseMixV2 run history](../../tianyi/models/highrise_mix/) · [Image definitions and versions](../../dockerfiles/README.md)

On MetaX C500, follow the [HighRiseMixV2 setup](../../tianyi/platforms/MUXI_C500/highrise_mix/README.md).
The C500 runner uses 25 DPM++ 2M Karras steps, guidance 9 and CPU seeds 42–141.
Compare it with the [matching A100 run](https://github.com/ACA-Lab/Tianyi/blob/ab8bc999fe201b913ff48f2c29e6a838825bb374f6d0059f9fe4cbc1cc8e4986/tianyi/models/highrise_mix/README.md)
at 512 × 768, which scored 0.75000.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix
```

To rescore a run in its default directory, keep the same model and prompt
count. For paired comparisons, follow the model’s scoring instructions.

```sh
# A100
python3 evaluation/geneval/evaluate.py --model highrise_mix --score-only

# MetaX C500
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix --score-only
```

| Prompts | A100 output directory | C500 output directory |
| --- | --- | --- |
| 100 | `outputs/<model>/geneval100/` | `outputs/<model>/geneval100_muxic500/` |
| 553 (`--full`) | `outputs/<model>/geneval553/` | `outputs/<model>/geneval553_muxic500/` |

| File | Contents |
| --- | --- |
| `requests.jsonl` | Prompt, seed and output path for each inference request |
| `images/<index>/` | Official metadata and generated PNG |
| `geneval_results.jsonl` | Per-image detections and correctness |
| `geneval_metrics.json` | Evaluated image count, category accuracies and macro average |

For a submission smoke test, `--smoke` runs the same generation and scoring steps for the first prompt. It writes to `geneval-smoke/` separately.

## MUXI C500

[Lametta](../../tianyi/platforms/MUXI_C500/lametta/README.md) uses the first
100 prompts with CPU seeds 42–141. C500 runs 50 DDIM steps at guidance 7.5.
The CPU decodes the FP16 latents and scores the 512 × 512 images. The reported
score is the mean of the single-object and two-object accuracies. Lametta
scored 0.76875 on C500 and 0.74375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lametta
```

[Tanger Candace v5](../../tianyi/platforms/MUXI_C500/tanger_candace_lora/README.md)
uses the same adapter file on A100 and C500. The evaluator runs the first 100
prompts, scores the images on CPU and averages the single-object and
two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tanger_candace_lora
~~~

[Evo-Ukiyoe v1](../../tianyi/platforms/MUXI_C500/evo_ukiyoe/README.md)
uses the first 100 prompts without a style suffix. Both platforms use CPU
seeds 42–141. The C500 evaluator runs Mask2Former on CPU and averages
accuracy over the 80 single-object and 20 two-object prompts by category.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evo_ukiyoe
~~~

To score the A100 images with the same detector, pass the A100 output directory.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evo_ukiyoe \
    --score-only --output-dir outputs/evo_ukiyoe/geneval100
~~~

[KappaNeuro Studio Ghibli Style](../../tianyi/platforms/MUXI_C500/kappaneuro_studio_ghibli_style/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The C500 evaluator
runs the detector on CPU and averages single-object and two-object accuracy.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kappaneuro_studio_ghibli_style
~~~

To score an A100 run with the same detector, copy its `geneval100` directory
under `outputs/kappaneuro_studio_ghibli_style/` and run the scorer on its own.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kappaneuro_studio_ghibli_style \
    --score-only --output-dir outputs/kappaneuro_studio_ghibli_style/geneval100
~~~

[SDXL IP Composition Adapter](../../tianyi/platforms/MUXI_C500/ip_composition_adapter_sdxl/README.md)
uses CLIP-H to guide the composition of each image from the matched COCO
photo or composite. Follow the model setup to prepare the A100 lookup
table, then run the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ip_composition_adapter_sdxl
```

On A100, use the same 100 prompts and COCO references.

```sh
python3 evaluation/geneval/evaluate.py --model ip_composition_adapter_sdxl
```

MistoLine uses the same 100 prompts and matched [COCO val2014][coco] references on both platforms. The runner downloads the source photos and reconstructs the seven two-photo composites. Both archived runs scored 0.66875.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mistoline_sdxl
~~~

[Shakker Depth](../../tianyi/platforms/MUXI_C500/shakker_flux_controlnet_depth/README.md)
uses 100 [COCO references](coco_val2014.jsonl), seeds 42–141 and 24 steps.
The C500 run saves the 512 × 512 DPT maps it feeds to ControlNet.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_controlnet_depth
~~~

[Compare with A100](#shakker-flux-depth-controlnet-on-c500) using the same RGB references.

[Jasper AI FLUX Depth ControlNet](../../tianyi/platforms/MUXI_C500/jasper_flux_controlnet_depth/README.md)
computes depth from each [COCO val2014 reference](coco_val2014_553.jsonl)
before sampling. Run all 553 prompts with the command below or omit
`--full` for the first 100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jasper_flux_controlnet_depth --full
```

[SDXL PiDiNet Sketch Adapter](../../tianyi/platforms/MUXI_C500/t2i_adapter_pidinet_sdxl/README.md)
extracts PiDiNet edges on CPU for the first 100 [COCO references](coco_val2014.jsonl).
SDXL uses 20 Euler steps, guidance 5, adapter strength 0.8 and CPU seeds
42–141. GenEval averages the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model t2i_adapter_pidinet_sdxl
```

For a [paired A100 run](#full-coco-comparison-on-a100), use `a100-cu124-pidinet`.

[SDXL depth Control-LoRA, rank 128](../../tianyi/platforms/MUXI_C500/control_lora_depth_128_sdxl/README.md)
uses the first 100 [COCO val2014 references](coco_val2014_553.jsonl).
Prepare depth maps on A100 and share `$HF_HOME/tianyi/midas-dpt` with C500.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas_MUXIC500
```

On C500, place the [shared lookup table](../../tianyi/platforms/MUXI_C500/pyramid_flow_sd3/README.md#inference)
in `outputs/a100-trig.npz` and evaluate the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model control_lora_depth_128_sdxl
```

On A100, run the [GenEval evaluator](evaluate.py) with the same first 100
COCO references and seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate --model control_lora_depth_128_sdxl
```

Xinsir Depth ControlNet uses the same COCO references. C500 estimates depth
from each reference image before generating the 100 GenEval outputs.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_depth_sdxl
~~~

For the full COCO-conditioned runs, the [reference list](coco_val2014_553.jsonl)
maps 553 prompts to 479 single photos and 74 two-photo composites. The
first 100 match the original subset. The runner downloads 627 distinct
[COCO val2014][coco] photos and verifies each JPEG before cropping. Image
selection matches object classes without using counts, colors or positions.
The score measures prompt adherence with a visual reference. It averages
six category accuracies and uses OpenCLIP ViT-L/14 with GELU for color tests.
See the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) for photo licenses.

[coco]: https://cocodataset.org/#download

SDXL StickerSheet appends the style suffix during generation. GenEval scores the first 100 original prompts on CPU. [StickerSheet inference](../../tianyi/platforms/MUXI_C500/sdxl_sticker_sheet/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_sticker_sheet
~~~

[RealVisXL v3.0](../../tianyi/platforms/MUXI_C500/realvis_xl_v3_0/README.md)
runs 25 DPM++ SDE Karras steps on 100 prompts. Each seed initializes both
the latent noise and the Brownian noise on CPU. With the same inference module, both A100 and
C500 passed 80/80 single-object and 16/20 two-object prompts. The mean
of the two category accuracies was **0.90**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v3_0
~~~

[Valorant Diffusion](../../tianyi/platforms/MUXI_C500/valorant_diffusion/README.md) uses CPU seeds 42–141 for the first 100 prompts and runs the GenEval detector on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model valorant_diffusion
```

Stable Diffusion v1.4 Original uses 50 PLMS steps on both platforms.
The evaluator runs the same 100 prompts and seeds.
[Stable Diffusion v1.4 inference](../../tianyi/platforms/MUXI_C500/sd_v1_4_original/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_v1_4_original
~~~

[Uncanny Valley on C500](../../tianyi/platforms/MUXI_C500/uncanny_valley/README.md)
uses the first 100 prompts, CPU seeds 42–141 and 50 DDIM steps, matching A100.
The detector runs on the allocated C500.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uncanny_valley
~~~

Unico Castagna 2.0 generates one image for each of the 100 prompts with
the same checkpoint and CPU seeds as A100.
[Unico inference](../../tianyi/platforms/MUXI_C500/unico_castagna_2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unico_castagna_2
~~~

Waifu Diffusion XL Aesthetic 0.9 uses the same 100 prompts and CPU seeds
on C500 and A100. [Waifu Diffusion XL inference](../../tianyi/platforms/MUXI_C500/waifu_diffusion_xl/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_xl
~~~

LonganMix uses the same 100 prompts and CPU seeds on C500 and A100.
[LonganMix inference](../../tianyi/platforms/MUXI_C500/longan_mix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longan_mix
~~~

Artstation Diffusion uses the same 100 prompts and CPU seeds on C500 and A100.
[Artstation Diffusion inference](../../tianyi/platforms/MUXI_C500/artstation_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model artstation_diffusion
~~~

[Boreal FLUX Dev v2](../../tianyi/platforms/MUXI_C500/boreal_flux_dev_v2/README.md)
uses the first 100 GenEval prompts with the default LoRA strength, matching
A100. The CPU scorer averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_flux_dev_v2
```

[BPModel](../../tianyi/platforms/MUXI_C500/bp_model/README.md) uses the
penultimate CLIP layer (`clip_skip=1`) for the first 100 prompts. The
evaluator scores the images on CPU and averages the two category accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bp_model
~~~

For an A100 comparison, copy `requests.jsonl` and the `images/*/metadata.jsonl`
files from `outputs/bp_model/geneval100_muxic500/` into a fresh
`outputs/bp_model/a100/` directory, preserving the subdirectories. Run the
same Python entry point on A100 to select the same CLIP layer.

~~~sh
TIANYI_OUTPUT_DIR="$PWD/outputs/bp_model/a100" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m tianyi.platforms.MUXI_C500.bp_model.infer --requests /outputs/requests.jsonl
~~~

Bring that directory back to the C500 host to score both runs with the same detector.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bp_model \
  --score-only --output-dir outputs/bp_model/a100
~~~

Phantasma Anime uses the model card's negative prompt with the same 100
GenEval prompts and seeds on both platforms.
[Phantasma Anime inference](../../tianyi/platforms/MUXI_C500/phantasma_anime/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model phantasma_anime
~~~

[ProtoThing 200](../../tianyi/platforms/MUXI_C500/protothing_200/README.md)
uses the first 100 prompts with CPU seeds 42–141. The A100 reference scored
**0.7375** with 74/80 single-object and 11/20 two-object prompts correct.
C500 scored **0.74375** with 75/80 and 11/20 correct, respectively.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protothing_200
~~~

DateMix uses 50 DDIM steps and the penultimate CLIP layer on both platforms.
[DateMix inference](../../tianyi/platforms/MUXI_C500/datemix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model datemix
~~~

Analog Diffusion uses the same 100 prompts and CPU seeds on both platforms.
[Analog Diffusion inference](../../tianyi/platforms/MUXI_C500/analog_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model analog_diffusion
~~~

Foto Assisted Diffusion v0 uses the 512 × 512 A100 settings and CPU seeds 42–141.
[Foto Assisted Diffusion v0 inference](../../tianyi/platforms/MUXI_C500/foto_assisted_diffusion_v0/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model foto_assisted_diffusion_v0
~~~

Fantasy Card Diffusion uses the same 100 prompts and CPU seeds as A100.
[Fantasy Card Diffusion inference](../../tianyi/platforms/MUXI_C500/fantasy_card_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantasy_card_diffusion
~~~

SVG-T2I uses the A100 T274M sampler with 50 DPM steps, guidance 4 and time shift 10.
[SVG-T2I inference](../../tianyi/platforms/MUXI_C500/svg_t2i/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svg_t2i
~~~

SynthwavePunk v2 uses the same 100 prompts and CPU seeds as A100.
[SynthwavePunk v2 inference](../../tianyi/platforms/MUXI_C500/synthwave_punk_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model synthwave_punk_v2
~~~

WavyFusion uses the same 100 prompts and CPU seeds as A100.
[WavyFusion inference](../../tianyi/platforms/MUXI_C500/wavyfusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wavyfusion
~~~

MagicalMix v2 uses CPU seeds 42–141 for the first 100 prompts.
Score the final 1024 × 1536 images after the 30-step refinement pass.
[MagicalMix v2 inference](../../tianyi/platforms/MUXI_C500/magical_mix_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model magical_mix_v2
~~~

FantasyMix uses the same 100 prompts and CPU seeds on both platforms.
[FantasyMix inference](../../tianyi/platforms/MUXI_C500/fantasy_mix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantasy_mix
~~~

Illustration Diffusion uses the 100 GenEval prompts without a style prefix.
[Illustration Diffusion inference](../../tianyi/platforms/MUXI_C500/illustration_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustration_diffusion
~~~

China Chic Illustration uses the same 100 prompts and CPU seeds as A100.
[China Chic Illustration inference](../../tianyi/platforms/MUXI_C500/china_chic_illustration/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model china_chic_illustration
~~~

HARDblend uses the first 100 prompts and device seeds 42–141.
[HARDblend inference](../../tianyi/platforms/MUXI_C500/hardblend/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hardblend
~~~

BG Visual Novel v0.3 uses the same 100 prompts and CPU seeds as A100.
[BG Visual Novel v0.3 inference](../../tianyi/platforms/MUXI_C500/bg_visualnovel_v03/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bg_visualnovel_v03
~~~

SD WikiArt v2 uses the same 100 prompts and CPU seeds as A100.
[SD WikiArt v2 inference](../../tianyi/platforms/MUXI_C500/sd_wikiart_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_wikiart_v2
~~~

Ranma Diffusion uses the same 100 prompts and CPU seeds as A100.
[Ranma Diffusion inference](../../tianyi/platforms/MUXI_C500/ranma_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ranma_diffusion
~~~

CloneDiffusion uses the same 100 prompts and CPU seeds as A100.
[CloneDiffusion inference](../../tianyi/platforms/MUXI_C500/clone_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clone_diffusion
~~~

epiCPhotoGasm uses the same 100 prompts and CPU seeds as A100.
[epiCPhotoGasm inference](../../tianyi/platforms/MUXI_C500/epic_photogasm/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_photogasm
~~~

Marvel What If Diffusion uses the same 100 prompts and CPU seeds as A100.
[Marvel What If Diffusion inference](../../tianyi/platforms/MUXI_C500/marvel_what_if_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model marvel_what_if_diffusion
~~~

HRRZG Style uses the same 100 prompts and CPU seeds as A100.
[HRRZG Style inference](../../tianyi/platforms/MUXI_C500/hrrzg_style/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hrrzg_style
~~~

Sygil Diffusion uses the same 100 prompts and CPU seeds as A100.
[Sygil Diffusion inference](../../tianyi/platforms/MUXI_C500/sygil_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sygil_diffusion
~~~

Norweigen Fjords uses the same 100 prompts and CPU seeds as A100.
[Norweigen Fjords inference](../../tianyi/platforms/MUXI_C500/norweigen_fjords/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model norweigen_fjords
~~~

Anything Midjourney v4.1 uses the same 100 prompts and CPU seeds as A100.
[Anything Midjourney v4.1 inference](../../tianyi/platforms/MUXI_C500/anything_midjourney_v4_1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_midjourney_v4_1
~~~

SD 1.5 DALLE-2 uses the same 100 prompts and CPU seeds as A100.
[SD 1.5 DALLE-2 inference](../../tianyi/platforms/MUXI_C500/sd15_dalle2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd15_dalle2
~~~

[Redshift Diffusion on MetaX C500](../../tianyi/platforms/MUXI_C500/redshift_diffusion/README.md)
uses the 512 × 512 checkpoint, 100 original prompts and CPU seeds 42–141.
To compare both platforms with the same CPU detector, copy the A100
`images` directory to `outputs/redshift_diffusion/a100/` for the second command.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model redshift_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model redshift_diffusion \
  --score-only --output-dir outputs/redshift_diffusion/a100
~~~

[Taiyi Stable Diffusion 1B Anime Chinese v0.1](../../tianyi/platforms/MUXI_C500/taiyi_sd_1b_anime_chinese/README.md)
uses the original 553 English prompts with CPU seeds 42–594 on both
platforms. The two color categories use OpenCLIP ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_anime_chinese --full
```

Taiyi Stable Diffusion 1B Chinese-EN v0.1 uses the same 100 prompts and CPU seeds as A100.
[Taiyi Stable Diffusion 1B Chinese-EN v0.1 inference](../../tianyi/platforms/MUXI_C500/taiyi_sd_1b_chinese_en/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_chinese_en
~~~

Taiyi Stable Diffusion 1B Chinese v0.1 uses the same 100 prompts and CPU seeds as A100.
[Taiyi Stable Diffusion 1B Chinese v0.1 inference](../../tianyi/platforms/MUXI_C500/taiyi_sd_1b_chinese/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_chinese
~~~

Tencent SRPO uses the same 100 prompts and CPU seeds as A100.
[Tencent SRPO inference](../../tianyi/platforms/MUXI_C500/tencent_srpo/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tencent_srpo
~~~

CounterfeitXL uses the same 100 prompts and CPU seeds as A100.
[CounterfeitXL inference](../../tianyi/platforms/MUXI_C500/counterfeit_xl/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_xl
~~~

FLUX.1 Krea Dev uses the same 100 prompts and CPU seeds as A100.
[FLUX.1 Krea Dev inference](../../tianyi/platforms/MUXI_C500/flux_1_krea_dev/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_krea_dev
~~~

[FLUX Krea BLAZE](../../tianyi/platforms/MUXI_C500/flux_krea_blaze/README.md)
uses the first 100 prompts and seeds 42–141. Run the eight-step workflow
and score the final 1920 × 1088 images on C500. The overall score averages
the single-object and two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_krea_blaze
~~~

Fluently XL Final uses the same 100 prompts and GPU seeds as A100.
[Fluently XL Final inference](../../tianyi/platforms/MUXI_C500/fluently_xl_final/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluently_xl_final
~~~

Fluently XL v4 uses the same 100 prompts and CPU seeds as A100.
[Fluently XL v4 inference](../../tianyi/platforms/MUXI_C500/fluently_xl_v4/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluently_xl_v4
~~~

Bria FIBO uses the same 100 prompts and GPU seeds as A100.
[Bria FIBO inference](../../tianyi/platforms/MUXI_C500/bria_fibo/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bria_fibo
~~~

MKLAN XXX NSFW Pony uses the same 100 prompts and CPU seeds as A100.
[MKLAN XXX NSFW Pony inference](../../tianyi/platforms/MUXI_C500/mklan_xxx_nsfw_pony/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mklan_xxx_nsfw_pony
~~~

iMontage uses the same balanced 100-prompt subset and seeds as A100.
[iMontage inference](../../tianyi/platforms/MUXI_C500/imontage/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model imontage
~~~

The Point Flux uses the same 100 prompts and CPU seeds as A100.
[The Point Flux inference](../../tianyi/platforms/MUXI_C500/the_point_flux/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model the_point_flux
~~~

Qinglong Detailed Eyes uses the same 100 prompts and CPU seeds as A100.
[Qinglong Detailed Eyes inference](../../tianyi/platforms/MUXI_C500/qinglong_detailed_eyes/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qinglong_detailed_eyes
~~~

[Z-Image-Turbo-Art on C500](../../tianyi/platforms/MUXI_C500/z_image_turbo_art/README.md)
uses the first 100 prompts and seeds 42–141. Place `a100-trig.npz` in
`outputs/` as described in the model guide. Both platforms scored 80/80
on single objects and 16/20 on two objects, for a mean of **0.9**.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_art
```

[Z-Image-Turbo DeJPEG Detailed on C500](../../tianyi/platforms/MUXI_C500/z_image_turbo_dejpeg/README.md)
uses the first 100 prompts and CPU seeds 42–141. Both platforms scored
80/80 for single objects and 18/20 for two objects, for a mean of **0.95**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_dejpeg
~~~

[Z-Image Alexandra Chando LoRA on C500](../../tianyi/platforms/MUXI_C500/z_image_alexandra_chando/README.md)
uses the first 100 prompts and CPU seeds 42–141. Both platforms scored
80/80 for single objects and 18/20 for two objects, for a mean of **0.95**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_alexandra_chando
~~~

Z-Image-Turbo SDA uses the same 100 prompts and CPU seeds as A100.
[Z-Image-Turbo SDA inference](../../tianyi/platforms/MUXI_C500/z_image_turbo_sda/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_sda
~~~

[Pixel Art Style on C500](../../tianyi/platforms/MUXI_C500/pixel_art_z_image_turbo/README.md)
uses the first 100 prompts unchanged, with CPU seeds 42–141.
C500 scored 80/80 for single objects and 16/20 for two objects.
A100 scored 80/80 and 15/20. Category means were **0.90** on C500
and **0.875** on A100.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_art_z_image_turbo
~~~

[RomixERR Z-Image-Turbo LoRA on C500](../../tianyi/platforms/MUXI_C500/romixerr_z_image_turbo_lora/README.md)
uses the first 100 prompts and CPU seeds 42–141. C500 scored 80/80 for
single objects and 15/20 for two objects. A100 scored 79/80 and 15/20.
The mean across categories was **0.875** on C500 and **0.86875** on A100.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model romixerr_z_image_turbo_lora
~~~

Double Exposure Diffusion uses the same 100 prompts and CPU seeds as A100.
[Double Exposure Diffusion inference](../../tianyi/platforms/MUXI_C500/double_exposure_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model double_exposure_diffusion
~~~

Epic Diffusion uses the same 100 prompts and CPU seeds as A100.
[Epic Diffusion inference](../../tianyi/platforms/MUXI_C500/epic_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_diffusion
~~~

FFXIV Cinematic Style v1.1 uses the same 100 prompts and CPU seeds as A100.
[FFXIV Cinematic Style v1.1 inference](../../tianyi/platforms/MUXI_C500/ffxiv_cinematic_style/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffxiv_cinematic_style
~~~

Epic Diffusion v1.1 uses the same 100 prompts and CPU seeds as A100.
[Epic Diffusion v1.1 inference](../../tianyi/platforms/MUXI_C500/epic_diffusion_v1_1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_diffusion_v1_1
~~~

Proteus v0.2 uses the same 100 prompts and GPU seeds as A100.
[Proteus v0.2 inference](../../tianyi/platforms/MUXI_C500/proteus_v0_2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_2
~~~

Tempest v0.1 uses the same 100 prompts and CPU seeds as A100.
[Tempest v0.1 inference](../../tianyi/platforms/MUXI_C500/tempest_v0_1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tempest_v0_1
~~~

DeciDiffusion v1.0 uses the same 100 prompts and CPU seeds as A100.
[DeciDiffusion v1.0 inference](../../tianyi/platforms/MUXI_C500/deci_diffusion_v1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model deci_diffusion_v1
~~~

[DeciDiffusion v2.0](../../tianyi/platforms/MUXI_C500/deci_diffusion_v2/README.md)
runs the first 100 prompts with seeds 42–141 and scores the images on CPU.
Both platforms use CPU noise, 16 requested steps with Squeezed DPM
(10 denoising steps), guidance 7.5 and guidance rescale 0.8.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model deci_diffusion_v2
~~~

Biriyani Food uses the same 100 prompts and CPU seeds as A100.
[Biriyani Food inference](../../tianyi/platforms/MUXI_C500/biriyani_food/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model biriyani_food
~~~

Shiba Dog uses the same 100 prompts and CPU seeds as A100.
[Shiba Dog inference](../../tianyi/platforms/MUXI_C500/shiba_dog/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shiba_dog
~~~

[FLUX 2D Game Assets](../../tianyi/platforms/MUXI_C500/flux_2d_game_assets/README.md)
uses the original 553 prompts and CPU seeds 42–594 on both platforms.
The score averages the six category accuracies. The two color categories
use OpenCLIP ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_2d_game_assets --full
```

FLUX Game Assets v2 LoRA uses the same 100 prompts and CPU seeds as A100.
[FLUX Game Assets v2 LoRA inference](../../tianyi/platforms/MUXI_C500/flux_game_assets_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_game_assets_v2
~~~

FLUX Seamless Texture LoRA uses the same 100 prompts and CPU seeds as A100.
[FLUX Seamless Texture LoRA inference](../../tianyi/platforms/MUXI_C500/flux_seamless_texture/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_seamless_texture
~~~

IconsMI App Icons uses the same 100 prompts and CPU seeds as A100.
[IconsMI App Icons inference](../../tianyi/platforms/MUXI_C500/iconsmi_app_icons/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iconsmi_app_icons
~~~

AniReal uses the same 100 prompts and CPU seeds as A100.
[AniReal inference](../../tianyi/platforms/MUXI_C500/anireal/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anireal
~~~

SDXL 1.0 ONNX uses the same 100 prompts and GPU seeds as A100.
[SDXL 1.0 ONNX inference](../../tianyi/platforms/MUXI_C500/sdxl_tensorrt/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_tensorrt
~~~

FLUX White Background LoRA uses the same 100 prompts and CPU seeds as A100.
[FLUX White Background LoRA inference](../../tianyi/platforms/MUXI_C500/flux_white_background/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_white_background
~~~

Cosmos uses the same 100 prompts and CPU seeds as A100.
[Cosmos inference](../../tianyi/platforms/MUXI_C500/cosmos/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos
~~~

[Cosmos Predict2 14B](../../tianyi/platforms/MUXI_C500/cosmos_predict2_14b_t2i/README.md)
runs inference and detection on one C500. Both C500 and A100 passed 80 of 80
single-object prompts and 20 of 20 two-object prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos_predict2_14b_t2i
~~~

ChilloutMix uses the same 100 prompts and CPU seeds as A100.
[ChilloutMix inference](../../tianyi/platforms/MUXI_C500/chilloutmix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilloutmix
~~~

[Ekmix Diffusion](../../tianyi/platforms/MUXI_C500/ekmix_diffusion/README.md)
uses the first 100 prompts with CPU seeds 42–141 and 50 DDIM steps. The
CPU detector scores the 80 single-object and 20 two-object prompts separately.
GenEval reports the mean of the two accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ekmix_diffusion
~~~

[ChilloutMix (windwhinny)](../../tianyi/platforms/MUXI_C500/chilloutmix_windwhinny/README.md)
uses the first 100 prompts with CPU seeds 42–141. The CPU detector accepted
79/80 single-object prompts on each platform and 10/20 two-object prompts
on C500 versus 11/20 on A100. Mean category accuracy was **0.74375** on
C500 and **0.76875** on A100.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilloutmix_windwhinny
~~~

[7th Heaven Izumi Abyssdiff](../../tianyi/platforms/MUXI_C500/seventh_heaven_izumi_abyssdiff/README.md)
uses the first 100 prompts with seeds 42–141. Both Karras passes use the
same seed, 15 steps and guidance 5. GenEval scores the final 808 × 1024
images on CPU and averages the single-object and two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_heaven_izumi_abyssdiff
~~~

Genshin Landscape Diffusion uses the same 100 prompts and CPU seeds as A100.
[Genshin Landscape Diffusion inference](../../tianyi/platforms/MUXI_C500/genshin_landscape_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model genshin_landscape_diffusion
~~~

[Replicant v1.0](../../tianyi/platforms/MUXI_C500/replicant_v1_0/README.md)
uses the first 100 prompts and CPU seeds 42–141. The CPU detector scores the
1024 × 1536 images after the second pass. The matching A100 run scored
**0.69375** with DPM++ 2M Karras. The older A100 score of 0.06875 used
a single PNDM pass at 512 × 512.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v1_0
~~~

Replicant v3.0 uses the same 100 prompts and CPU seeds as A100.
[Replicant v3.0 inference](../../tianyi/platforms/MUXI_C500/replicant_v3_0/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v3_0
~~~

DucHaiten AIart uses the first 100 prompts and CPU seeds 42–141 for initial and ancestral noise.
[DucHaiten AIart inference](../../tianyi/platforms/MUXI_C500/duchaiten_aiart/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model duchaiten_aiart
~~~

Diffusion Fashion uses the same 100 prompts and CPU seeds as A100.
[Diffusion Fashion inference](../../tianyi/platforms/MUXI_C500/diffusion_fashion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model diffusion_fashion
~~~

Texture Diffusion uses the same 100 prompts and CPU seeds as A100.
[Texture Diffusion inference](../../tianyi/platforms/MUXI_C500/texture_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model texture_diffusion
~~~

[DMD2 on C500](../../tianyi/platforms/MUXI_C500/dmd2/README.md) uses four LCM
steps and CPU seeds 42–141. Both platforms passed 80/80 single-object prompts.
A100 passed 16/20 two-object prompts and C500 passed 15/20, giving category
means of **0.90** and **0.875** respectively.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dmd2
~~~

DreamShaper XL Lightning uses 50 Euler steps and guidance 7.5 for the
same 100 prompts and CPU seeds as A100.
[DreamShaper XL Lightning inference](../../tianyi/platforms/MUXI_C500/dreamshaper_xl_lightning/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_lightning
~~~

DreamShaper 8 uses the same 100 prompts and CPU seeds as A100.
[DreamShaper 8 inference](../../tianyi/platforms/MUXI_C500/dreamshaper_8/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_8
~~~

Lowpoly World uses the same 100 prompts and CPU seeds as A100.
[Lowpoly World inference](../../tianyi/platforms/MUXI_C500/lowpoly_world/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lowpoly_world
~~~

Spider-Verse Diffusion uses the same 100 prompts and CPU seeds as A100.
[Spider-Verse Diffusion inference](../../tianyi/platforms/MUXI_C500/spider_verse_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spider_verse_diffusion
~~~

VOXO uses the same 100 prompts and CPU seeds as A100.
[VOXO inference](../../tianyi/platforms/MUXI_C500/voxo/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxo
~~~

FLUX.1 Schnell–Dev Merged uses the same 100 prompts and CPU seeds as A100.
[FLUX.1 Schnell–Dev Merged inference](../../tianyi/platforms/MUXI_C500/flux_schnell_dev_merged/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_schnell_dev_merged
~~~

Arcane Diffusion uses the same 100 prompts and CPU seeds as A100.
[Arcane Diffusion inference](../../tianyi/platforms/MUXI_C500/arcane_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model arcane_diffusion
~~~

Archer Diffusion uses the same 100 prompts and CPU seeds as A100.
[Archer Diffusion inference](../../tianyi/platforms/MUXI_C500/archer_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model archer_diffusion
~~~

Elden Ring Diffusion uses the same 100 prompts and CPU seeds as A100.
[Elden Ring Diffusion inference](../../tianyi/platforms/MUXI_C500/elden_ring_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model elden_ring_diffusion
~~~

Ghibli Diffusion uses the same 100 prompts and CPU seeds as A100.
[Ghibli Diffusion inference](../../tianyi/platforms/MUXI_C500/ghibli_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ghibli_diffusion
~~~

mo-di-diffusion uses the same 100 prompts and CPU seeds as A100.
[mo-di-diffusion inference](../../tianyi/platforms/MUXI_C500/mo_di_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mo_di_diffusion
~~~

Nitro Diffusion uses the same 100 prompts and CPU seeds as A100.
[Nitro Diffusion inference](../../tianyi/platforms/MUXI_C500/nitro_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitro_diffusion
~~~

BK-SDM Tiny uses the same 100 prompts and CPU seeds as A100.
[BK-SDM Tiny inference](../../tianyi/platforms/MUXI_C500/bk_sdm_tiny/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bk_sdm_tiny
~~~

[Midsommar Cartoon](../../tianyi/platforms/MUXI_C500/midsommar_cartoon/README.md)
uses the same 100 prompts and seeds 42–141 as A100. The C500 launcher enables
A100-compatible device sampling for all 100 images. Scoring runs on the CPU.
The GenEval mean was 0.86250 on A100 and 0.86250 on C500.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midsommar_cartoon
~~~

[BandW Manga](../../tianyi/platforms/MUXI_C500/bandw_manga/README.md)
uses the same 100 prompts and device generator seeds as A100. Scoring runs on the CPU.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bandw_manga
~~~

Basil Mix uses the same 100 prompts and CPU seeds as A100.
[Basil Mix inference](../../tianyi/platforms/MUXI_C500/basil_mix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model basil_mix
~~~

PaperCutCraft v1 uses the same 100 prompts and CPU seeds as A100.
[PaperCutCraft v1 inference](../../tianyi/platforms/MUXI_C500/papercutcraft_v1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model papercutcraft_v1
~~~

Robo Diffusion uses the same 100 prompts and CPU seeds as A100.
[Robo Diffusion inference](../../tianyi/platforms/MUXI_C500/robo_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model robo_diffusion
~~~

[CharHelper V2 on MetaX C500](../../tianyi/platforms/MUXI_C500/charhelper/README.md)
uses the first 100 prompts and CPU seeds 42–141. For the A100 comparison,
generate 768 × 768 images with 50 PNDM steps and guidance 7.5 on both cards.
The CPU detector scores single-object and two-object prompts separately,
then GenEval averages the two accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model charhelper
~~~

Dark Victorian Artstyle uses the same 100 prompts and CPU seeds as A100.
[Dark Victorian Artstyle inference](../../tianyi/platforms/MUXI_C500/dark_victorian_artstyle/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dark_victorian_artstyle
~~~

Fantassified Icons uses the same 100 prompts and CPU seeds as A100.
[Fantassified Icons inference](../../tianyi/platforms/MUXI_C500/fantassified_icons/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantassified_icons
~~~

Poolsuite Diffusion uses the same 100 prompts and CPU seeds as A100.
[Poolsuite Diffusion inference](../../tianyi/platforms/MUXI_C500/poolsuite_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model poolsuite_diffusion
~~~

Kawaiinimal Icons uses the same 100 prompts and CPU seeds as A100.
[Kawaiinimal Icons inference](../../tianyi/platforms/MUXI_C500/kawaiinimal_icons/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kawaiinimal_icons
~~~

Fantassified Icons v2 uses the same 100 prompts and CPU seeds as A100.
[Fantassified Icons v2 inference](../../tianyi/platforms/MUXI_C500/fantassified_icons_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantassified_icons_v2
~~~

Luna Diffusion uses the same 100 prompts and CPU seeds as A100.
[Luna Diffusion inference](../../tianyi/platforms/MUXI_C500/luna_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model luna_diffusion
~~~

Nail Set Diffuser uses the same 100 prompts and CPU seeds as A100.
[Nail Set Diffuser inference](../../tianyi/platforms/MUXI_C500/nail_set_diffuser/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nail_set_diffuser
~~~

Disco Diffusion Style uses the same 100 prompts and CPU seeds as A100.
[Disco Diffusion Style inference](../../tianyi/platforms/MUXI_C500/disco_diffusion_style/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model disco_diffusion_style
~~~

Hergé Style uses the same 100 prompts and CPU seeds as A100.
[Hergé Style inference](../../tianyi/platforms/MUXI_C500/herge_style/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model herge_style
~~~

SamDoesArt v3 uses the same 100 prompts and CPU seeds as A100.
[SamDoesArt v3 inference](../../tianyi/platforms/MUXI_C500/samdoesart_v3/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model samdoesart_v3
~~~

NeverEnding Dream 1.22 uses 20 PNDM steps and the same 100 GPU seeds as A100.
[NeverEnding Dream 1.22 inference](../../tianyi/platforms/MUXI_C500/never_ending_dream_1_22/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model never_ending_dream_1_22
~~~

DreamShaper 7 uses the same 100 prompts and CPU seeds as A100.
[DreamShaper 7 inference](../../tianyi/platforms/MUXI_C500/dreamshaper_7/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_7
~~~

[Monetico](../../tianyi/platforms/MUXI_C500/monetico/README.md) uses the first
100 prompts with CPU seeds 42–141. The C500 evaluator runs Mask2Former on
the CPU and averages the single-object and two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model monetico
~~~

To score the A100 images with the same CPU detector, point the evaluator
to the directory containing the A100 `images/` tree.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model monetico \
    --score-only --output-dir outputs/monetico/a100
~~~

MeinaMix v11 uses the same 100 prompts and CPU seeds as A100.
[MeinaMix v11 inference](../../tianyi/platforms/MUXI_C500/meina_mix_v11/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meina_mix_v11
~~~

Stable Diffusion Pokémon uses the same 100 prompts and CPU seeds as A100.
[Stable Diffusion Pokémon inference](../../tianyi/platforms/MUXI_C500/sd_pokemon/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_pokemon
~~~

Stable Diffusion Naruto uses the same 100 prompts and CPU seeds as A100.
[Stable Diffusion Naruto inference](../../tianyi/platforms/MUXI_C500/sd_naruto/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_naruto
~~~

Furry Diffusion uses the same 100 prompts and CPU seeds as A100.
[Furry Diffusion inference](../../tianyi/platforms/MUXI_C500/furry_diffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model furry_diffusion
~~~

Nilaier Waifu Diffusers uses the same 100 prompts and CPU seeds as A100.
[Nilaier Waifu Diffusers inference](../../tianyi/platforms/MUXI_C500/nilaier_waifu_diffusers/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nilaier_waifu_diffusers
~~~

[ReV Animated v1.2.2](../../tianyi/platforms/MUXI_C500/rev_animated_v122/README.md)
uses the first 100 prompts and CPU seeds 42–141. Both A100 and C500 scored
**0.825** with 80/80 single-object and 13/20 two-object prompts correct.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rev_animated_v122
~~~

SakuraMix v4 uses the same 100 prompts and CPU seeds as A100.
[SakuraMix v4 inference](../../tianyi/platforms/MUXI_C500/sakura_mix_v4/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sakura_mix_v4
~~~

[Lumatales-FL on C500](../../tianyi/platforms/MUXI_C500/shakker_lumatales/README.md)
adds the trigger phrase to the first 100 prompts and uses CPU seeds 42–141.
The runner fuses the LoRA at strength 0.9 and generates 800 × 1920 images
in 24 steps with guidance 3.5. GenEval scores the original object descriptions.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_lumatales
~~~

[Softpasty FLUX Dev](../../tianyi/platforms/MUXI_C500/softpasty_flux_dev/README.md)
uses the first 100 prompts unchanged. The CPU evaluator scored 74/80
single-object and 10/20 two-object prompts correctly on C500. Averaging
the two category accuracies gives **0.7125** on C500 and **0.68125** on A100.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model softpasty_flux_dev
~~~

[SoftServe Anime](../../tianyi/platforms/MUXI_C500/softserve_anime/README.md)
runs the first 100 prompts with CPU seeds 42–141, 20 steps and guidance 3.5.
The launcher appends `sftsrv style illustration` before tokenization.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model softserve_anime
~~~

AnyPastel uses the AnyPastel-nsfw-fp16 checkpoint and the first 100 prompts with CPU seeds 42–141.
[AnyPastel inference](../../tianyi/platforms/MUXI_C500/any_pastel/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model any_pastel
~~~

Emoji Diffusion uses the same 100 prompts and CPU seeds as A100.
[Emoji Diffusion inference](../../tianyi/platforms/MUXI_C500/emoji_diffusion/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model emoji_diffusion
```

[TrinArt Stable Diffusion](../../tianyi/platforms/MUXI_C500/trinart_cuda_successor/README.md)
uses the author's TrinArt Characters 19.2M checkpoint with the A100 negative
prompt and GPU seeds 42–141. The category mean was 0.4125 on both platforms.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_cuda_successor
~~~

Trinart Stable Diffusion v2 uses the same 100 prompts and CPU seeds as A100.
[Trinart Stable Diffusion v2 inference](../../tianyi/platforms/MUXI_C500/trinart_stable_diffusion_v2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_stable_diffusion_v2
~~~

FLUX Yarn Art LoRA uses the same 100 prompts and GPU seeds as A100.
[FLUX Yarn Art LoRA inference](../../tianyi/platforms/MUXI_C500/flux_yarn_art/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_yarn_art
~~~

GuoFeng 3.4 uses the same 100 prompts and CPU seeds as A100.
[GuoFeng 3.4 inference](../../tianyi/platforms/MUXI_C500/guofeng_3_4/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model guofeng_3_4
~~~

epiCRealism uses the same 100 prompts and CPU seeds as A100.
[epiCRealism inference](../../tianyi/platforms/MUXI_C500/epic_realism/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_realism
~~~

AbsoluteReality uses the same 100 prompts and CPU seeds as A100.
[AbsoluteReality inference](../../tianyi/platforms/MUXI_C500/absolute_reality/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model absolute_reality
~~~

OpenDalle v1.1 uses the first 100 GenEval prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_dalle_v1_1
~~~

AbyssOrangeMix2 uses the same 100 prompts and CPU seeds as A100.
[AbyssOrangeMix2 inference](../../tianyi/platforms/MUXI_C500/abyss_orange_mix_2/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model abyss_orange_mix_2
~~~

7th Test uses the same 100 prompts and CPU seeds as A100.
[7th Test inference](../../tianyi/platforms/MUXI_C500/seventh_test/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_test
~~~

Proteus RunDiffusion uses the first 100 prompts and CPU seeds 42–141.
[Proteus RunDiffusion inference](../../tianyi/platforms/MUXI_C500/proteus_rundiffusion/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_rundiffusion
~~~

Photon v1 uses the same 100 prompts and GPU seeds as A100.
[Photon v1 inference](../../tianyi/platforms/MUXI_C500/photon_v1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model photon_v1
~~~

AmbientMix uses CPU seeds 42–141 for the first 100 prompts.
GenEval scores the 1280 × 1920 images after UltraSharp and 10 refinement steps.
[AmbientMix inference](../../tianyi/platforms/MUXI_C500/ambientmix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ambientmix
~~~

[SD Anime Futuristic Armor](../../tianyi/platforms/MUXI_C500/sd_anime_futuristic_armor/README.md)
uses the same 5,000-step training checkpoint as A100. It generates one image
for each of the first 100 prompts with 20 DDIM steps and device seeds 42–141.
Mask2Former runs on CPU. The score averages the success rates of the 80
single-object and 20 two-object prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_anime_futuristic_armor
~~~

SemiRealMix uses the same 100 prompts and CPU seeds as A100.
[SemiRealMix inference](../../tianyi/platforms/MUXI_C500/semi_real_mix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model semi_real_mix
~~~

[JujoHotaru Comic 1 eye LoRA](../../tianyi/platforms/MUXI_C500/jujohotaru_comic_eye/README.md)
uses the unfused SD 1.5 adapter at weight 1.0 with FP32 VAE decoding.
Both platforms use the original 553 prompts and CPU seeds 42–594.
GenEval checks colors with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jujohotaru_comic_eye --full
```

[NoobAI XL V-Pred 1.0](../../tianyi/platforms/MUXI_C500/noobai_xl_vpred_1_0/README.md)
uses 28 Euler steps with v-prediction, zero terminal SNR and guidance 5
at 832 × 1216. GenEval runs all 553 prompts with CPU seeds 42–594 and
averages six category accuracies. The two color tests use OpenCLIP ViT-L/14
with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model noobai_xl_vpred_1_0 --full
```

[NoobAI XL 1.1](../../tianyi/platforms/MUXI_C500/noobai_xl_1_1/README.md)
generates illustrations with Euler a at 832 × 1216, 30 steps and guidance 6.
For the first 100 prompts, the runner uses CPU seeds 42–141 and an empty
negative prompt. GenEval averages the single-object and two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model noobai_xl_1_1
~~~

MergeStove 2.5D uses the same 100 prompts and CPU seeds as A100.
[MergeStove 2.5D inference](../../tianyi/platforms/MUXI_C500/mergestove_2_5d/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mergestove_2_5d
~~~

AniMix uses the first 100 GenEval prompts and CPU seeds 42–141.
Generate 576 × 768 images with 20 DPM++ 2M Karras steps, guidance 7
and CLIP skip 1. The detector runs on C500.
[AniMix inference](../../tianyi/platforms/MUXI_C500/animix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animix
~~~

Realistic Vision v5.1 uses the same 100 prompts and CPU seeds as A100.
[Realistic Vision v5.1 inference](../../tianyi/platforms/MUXI_C500/realistic_vision_v51/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v51
~~~

Chilled Remix v2 uses the same 100 prompts and GPU seeds as A100.
[Chilled Remix v2 inference](../../tianyi/platforms/MUXI_C500/chilled_remix/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilled_remix
~~~

BracingEvoMix v1 uses EasyNegative and CLIP skip 2 on the first 100 prompts with CPU seeds 42–141.
[BracingEvoMix v1 inference](../../tianyi/platforms/MUXI_C500/bracing_evo_mix_v1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bracing_evo_mix_v1
~~~

LittleStepMix v1 uses the same 100 prompts and CPU seeds as A100.
[LittleStepMix v1 inference](../../tianyi/platforms/MUXI_C500/little_step_mix_v1/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model little_step_mix_v1
~~~

[Shakker FLUX Union Pro Canny](../../tianyi/platforms/MUXI_C500/shakker_flux_union_canny/README.md)
derives Canny edges from the matched COCO references and runs 24 steps.
Requests 0, 1, 50 and 51 use sequential CPU offload. The other requests
use model CPU offload. Each group runs in a separate process so the first
pipeline releases its weights before the next one loads. Omit `--full` for
the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_union_canny --full
```

For a [paired A100 run](#full-coco-comparison-on-a100), use `a100-cu124-py310` with the same 24-step entry point.

XLabs FLUX ControlNet Depth v3 uses the matched COCO references with
DPT Hybrid MiDaS to estimate depth at inference time.
[XLabs Depth inference](../../tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_depth_v3/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_depth_v3
~~~

XLabs FLUX ControlNet HED v3 uses the same 100 matched COCO references
as A100. The launcher detects edges from each reference at inference time.
[XLabs HED inference](../../tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_hed_v3/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_hed_v3
~~~

[Mann-E Dreams](../../tianyi/platforms/MUXI_C500/mann_e_dreams/README.md) uses
8 DPM-Solver++ steps with Karras sigmas, guidance 3 and CLIP skip 1 at 768 × 768.
The first 100 prompts use CPU seeds 42–141 and an empty negative prompt.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mann_e_dreams
~~~

For an A100 comparison, run the same [inference module](../../tianyi/platforms/MUXI_C500/mann_e_dreams/infer.py)
and [configuration](../../tianyi/platforms/MUXI_C500/mann_e_dreams/config.json) with
Diffusers 0.36.0 and Transformers 4.51.3. The original A100 entry uses 50 Euler
steps at 512 × 512 and guidance 7.5. Score both sets of images with the same CPU detector.

[Animagine XL](../../tianyi/platforms/MUXI_C500/animagine_xl/README.md)
uses the author's negative prompt, 50 Euler ancestral steps and guidance 12.
It scores 100 watermarked 1024 × 1024 images on CPU with seeds 42–141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl
~~~

[Vishu the Cat](../../tianyi/platforms/MUXI_C500/vishu_the_cat/README.md)
uses 50 PNDM steps, guidance 7.5 and CPU seeds 42–141. The CPU detector
scores the first 100 prompts. See [Vishu the Cat on A100](#vishu-the-cat-on-a100)
to reproduce the comparison.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vishu_the_cat
~~~

[Lumière Alpha on C500](../../tianyi/platforms/MUXI_C500/flux_lumiere_alpha/README.md)
uses 30 Euler steps with a beta schedule and FLUX guidance 3 at 1408 × 1408.
GenEval scores the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lumiere_alpha
```

Build the [shared C500 image](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)
and choose the command for your model. GenEval downloads the Mask2Former
and OpenCLIP weights on first use.

[Eric Cat](../../tianyi/platforms/MUXI_C500/flux_eric_cat/README.md) uses
BF16 FLUX.1-dev with 28 steps and guidance 3.5. The model adds its trigger
during inference. Both generation and detection run on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_eric_cat
```

These models generate images on C500 and run the detector on the host CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_detailer_xl_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_pencil_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model absolute_reality_v1_8_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_0_base
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v4_5
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_turbo_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cafe_instagram_unofficial
python3 -m evaluation.geneval.evaluate_MUXIC500 --model canopus_flux_face_realism
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nerijs_flux_dark_fantasy
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cats_musical_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_v6
python3 -m evaluation.geneval.evaluate_MUXIC500 --model comic_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model common_canvas_xl_c
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_2_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_for_learning_2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v2_5
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v3_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberpunk_anime_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dahi_puri
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dgspitzer_art_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model disney_pixar_cartoon
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreambox_mix
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_anime_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_diffusion_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gta5_artwork_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_2021_art
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hitokomoru_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model japanese_stable_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lykon_anylora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelcascade128
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_test01
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_3_5_medium_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_perturbed_attention_guidance
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_skin_style
python3 -m evaluation.geneval.evaluate_MUXIC500 --model portrait_plus
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_360_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_rebalance_v1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mf_base
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bernini_diffusers
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_photoreal_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_photoreal_2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_v2_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_risitas
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_zipang
python3 -m evaluation.geneval.evaluate_MUXIC500 --model artiwaifu_diffusion_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model asymflux2_klein_9b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow_v0_2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow_v0_3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model azzy
python3 -m evaluation.geneval.evaluate_MUXIC500 --model balloon_art_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sana_1600m_512
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dungeons_and_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_2512
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_2512_lightning_4step
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_realism
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rsq_qwen_image
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_qwen_image
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_qwen_image_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_flux_dev_q4_k_s
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_flux_schnell_q4_k_s
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_flux_lite_8b_alpha_q4_k_s
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_qwen_image_q6_k
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_flux_1_krea_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model calcuis_hidream_i1_full_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model calcuis_lumina2_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model falai_flux2_dev_turbo_q8_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffusion_xl_base
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_cinestill
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev2pro
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_dedistilled_mix_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_dev_abliterated
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_dev_abliterated_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_monochrome_manga
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_rolls_royce_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_ghibsky_illustration
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_srpo_rank128_rq
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v3_0_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v4_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v5_0_lightning
python3 -m evaluation.geneval.evaluate_MUXIC500 --model redshift_diffusion_768
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_anime_v52
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxs_1b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdvn_flux_dev_v1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seek_art_mega
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pola_photo_flux
python3 -m evaluation.geneval.evaluate_MUXIC500 --model postercraft_v1_rl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_infinity
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_v2_2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x3_4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x5_3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x5_8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model studio_ghibli_redmond_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_sdnq_uint4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model knollingcase
python3 -m evaluation.geneval.evaluate_MUXIC500 --model knollingcase_sd2_embedding
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ligne_claire_anime_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model live_arca_mix
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_finetune
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_next_sft
python3 -m evaluation.geneval.evaluate_MUXIC500 --model majicmix_realistic_v6
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitrofusion_realism
python3 -m evaluation.geneval.evaluate_MUXIC500 --model inkpunk_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anylora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_preservation
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hasbulla
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iso_cities
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_redmond
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_redmond_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longcat_image_dev
python3 -m evaluation.geneval.evaluate_MUXIC500 --model itercomp
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jwst_deep_space_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kolors
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tron_legacy_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rpg_v4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model semix_v1_b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cozy_book_800
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_flux_80s_cyberpunk
python3 -m evaluation.geneval.evaluate_MUXIC500 --model future_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model half_illustration
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_3_xl_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_3_xl_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ssd_1b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ssd_1b_anime_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_v1_3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney_v4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model panorama_360_diffusion_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model papercut_sdxl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ikea_instructions_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model photorealistic_fuen_v1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paragon_v1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paper_cut_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model poison
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sd14_cuda
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sd2_base_cuda
python3 -m evaluation.geneval.evaluate_MUXIC500 --model coreml_sd21_base_cuda
python3 -m evaluation.geneval.evaluate_MUXIC500 --model orange_mixs_aom3a1b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fuzzyhazel
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_8_comfy
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rouwei_08
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v6_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluxteus_v1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_party_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model manojb_sd21_base
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ooo_anima
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evo_sdxl_jp
python3 -m evaluation.geneval.evaluate_MUXIC500 --model biglove_klein_1_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model klein_ghost_mannequin
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_blue_eye_samurai
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_m87
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_realism_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_realism_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_turbo_hd_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anima_pencil_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anima_yume
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_union_pro_2_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qai_sd15_cuda
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuerstchen
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bad_artist
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yuzu_lemon_chai_latte_v9_5
python3 -m evaluation.geneval.evaluate_MUXIC500 --model holodayo_xl_2_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aurora_one
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kenshi_01_clipfix
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_next_t2i
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clarity_v3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v1_curated
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lcm_dreamshaper_v7
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmind_vega_rt
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_paper_cutouts
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_wrong_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v5
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vintedois_diffusion_v0_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxel_art_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model woolitize
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_sdxlvae_t5
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_xl_2_1024_ms
python3 -m evaluation.geneval.evaluate_MUXIC500 --model plasmo_woolitize
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_epic_realism
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_tarot
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_animex_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_ghibli_art
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_midjourney_mix2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmoe_sd_4x2_v0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_base_0_9
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_flash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_lightning_4step_unet
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_yarn_art_style
python3 -m evaluation.geneval.evaluate_MUXIC500 --model min_illust_background_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model classic_anim_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cornflower_v7
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_v9
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xi_v11
python3 -m evaluation.geneval.evaluate_MUXIC500 --model something_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model plat_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model everyjourney_sdxl_0_9
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_dpo_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hitokomoru_diffusion_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v3_0_vae
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v1_4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aom3_hll4_final
python3 -m evaluation.geneval.evaluate_MUXIC500 --model superhero_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model supermarionation
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tencent_flux_mini
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tiny_sd
python3 -m evaluation.geneval.evaluate_MUXIC500 --model small_sd
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_cascade
python3 -m evaluation.geneval.evaluate_MUXIC500 --model umeairt_flux_modern_pixel_art
python3 -m evaluation.geneval.evaluate_MUXIC500 --model super_cereal_sdxl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_xl_3_5b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos_predict2_2b_t2i
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hyper_sdxl_8step_cfg
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pcm_sdxl_normalcfg_4step
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_little_tinies
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_refiner_0_9
python3 -m evaluation.geneval.evaluate_MUXIC500 --model small_stable_diffusion_v0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model easyfluff_v11_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hll_5b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rudalle_malevich
python3 -m evaluation.geneval.evaluate_MUXIC500 --model food_crit
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vox2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxel_ish
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_graffiti
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_papercut
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_paintart
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mitsua_diffusion_one
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreambooth_avatar
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shirataki_mix
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_qw
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_z
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_live_3d
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_vector_journey
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v4_0_novae
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v5_1_novae
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fal_flux2_dev_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model heartsync_flux_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_mega
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_mini
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flax_dalle_mini
python3 -m evaluation.geneval.evaluate_MUXIC500 --model eimis_semi_realistic
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffusion_xl_dreamshaper_lora
python3 -m evaluation.geneval.evaluate_MUXIC500 --model klein_pixel_art
python3 -m evaluation.geneval.evaluate_MUXIC500 --model watercolor_style_xl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wd_1_5_beta
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hypernetwork_collection_1l52ve
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny_v3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_ip_adapter_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xverse
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_anime
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_fun_distill_4step
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zipatrious_xl_v1_0b
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_i1_full_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_i1_fast_q4_k_m
```

[SDXL Yarn Art Style on C500](../../tianyi/platforms/MUXI_C500/sdxl_yarn_art_style/README.md)
adds the style suffix and negative prompt during generation. GenEval scores
the original 100 prompts on CPU with seeds 42–141.

These models use C500 for both generation and scoring. Keep the card
available when running `--score-only`.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flash_sd3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_derrida
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelart_redmond
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stickers_redmond
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev_2604
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_fp8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitro_e
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_v1_4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certain_model
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certainty
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aniflatmix_v2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bizgen
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clandestine_xl_1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dpo_sd15_text2image_v1
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model guohua_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hassanblend_1_4
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hassanblend_1_5_1_2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_xl_v1_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model linaqruf_anything_v3_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mitsua_diffusion_cc0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nsfw_uncensored
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_1024px_aesthetic
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v6_0_b1_novae
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v2_0
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sammod
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxs_512_0_9
python3 -m evaluation.geneval.evaluate_MUXIC500 --model timeless_diffusion
python3 -m evaluation.geneval.evaluate_MUXIC500 --model toonimies_2_5d
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wd_1_5_beta2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wd_1_5_beta3
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zb_tech_text_to_image
```

[HiDream-I1-Dev on C500](../../tianyi/platforms/MUXI_C500/hidream_i1_dev/README.md)
uses three cards for generation and the first card for Mask2Former scoring.
Set `MUXI_RENDER_DEVICES` to the three allocated render nodes and provide
`HF_TOKEN` for the gated Llama text encoder. The score averages accuracy
over the 80 single-object prompts and the 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_i1_dev
```

[Stable Diffusion 3.5 Medium](../../tianyi/platforms/MUXI_C500/stable_diffusion_3_5_medium/README.md)
uses the first 100 prompts with device seeds 42–141. Set `HF_TOKEN` for the
gated weights. GenEval runs Mask2Former on CPU and averages accuracy over
the 80 single-object prompts and the 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_medium
```

[Complex Lineart](../../tianyi/platforms/MUXI_C500/complex_lineart/README.md)
uses all 553 GenEval prompts with CPU seeds 42–594. The runner uses the
same 768 × 768 inputs, 50 PNDM steps and guidance 7.5 as the A100 preset.
OpenCLIP ViT-L/14 with GELU scores the two color categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model complex_lineart --full
```

[Kohaku XL Delta](../../tianyi/platforms/MUXI_C500/kohaku_xl_delta/README.md)
uses all 553 prompts at 512 × 512. The two color categories use OpenCLIP
ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohaku_xl_delta --full
```

[Kohaku XL Epsilon](../../tianyi/platforms/MUXI_C500/kohaku_xl_epsilon/README.md)
generates all 553 images at 512 × 512 with CPU seeds 42–594. The C500
evaluator uses OpenCLIP ViT-L/14 with GELU for the two color categories
and reports the mean accuracy across all six categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohaku_xl_epsilon --full
```

[Kohbanye Pixel Art Style](../../tianyi/platforms/MUXI_C500/kohbanye_pixel_art_style/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
The single-image example adds `pixelartstyle` for the style. GenEval leaves
that word out and scores the two color categories with OpenCLIP ViT-L/14
and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohbanye_pixel_art_style --full
```

[Kurzgesagt Style Finetune](../../tianyi/platforms/MUXI_C500/kurzgesagt_style_finetune/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
GenEval scores the two color categories with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kurzgesagt_style_finetune --full
```

[Mickey 1928](../../tianyi/platforms/MUXI_C500/mickey_1928/README.md)
uses all 553 prompts at 512 × 512. The two color categories use OpenCLIP
ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mickey_1928 --full
```

For a paired A100 run, copy the C500 output to
`outputs/mickey_1928/c500/geneval553/` on A100. Use the same inference
module so both runs load the Hugging Face VAE with watermarking disabled.
Generate from the same requests, then score both sets on A100.

```bash
model=mickey_1928
base="$PWD/outputs/$model"
mkdir "$base/geneval553"
(cd "$base/c500/geneval553" && cp --parents requests.jsonl images/*/metadata.jsonl "$base/geneval553/")
TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only --output-dir "$base/c500"
```

[Paint Journey v2](../../tianyi/platforms/MUXI_C500/paint_journey_v2/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
GenEval scores the two color categories with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paint_journey_v2 --full
```

[Pokémon Stable Diffusion](../../tianyi/platforms/MUXI_C500/pokemon_stable_diffusion/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
GenEval scores the two color categories with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pokemon_stable_diffusion --full
```

[Trainer Sprite Pixel Art](../../tianyi/platforms/MUXI_C500/pokemon_trainer_sprite_pixelart/README.md)
uses all 553 prompts at 768 × 768 with CPU seeds 42–594. The C500 detector
uses OpenCLIP ViT-L/14 with GELU for both color categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pokemon_trainer_sprite_pixelart --full
```

[SD PixelArt SpriteSheet Generator](../../tianyi/platforms/MUXI_C500/pixelart_spritesheet_generator/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
GenEval scores the two color categories with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelart_spritesheet_generator --full
```

The [A100 example](../../tianyi/models/pixelart_spritesheet_generator/README.md) scores
100 prompts by default. For a 553-prompt comparison, copy the C500
`geneval553_muxic500/images` directory to
`outputs/pixelart_spritesheet_generator/c500/geneval553/images` on the A100 host.
Generate the A100 images and score both sets there.

```sh
python3 -m evaluation.geneval.evaluate --model pixelart_spritesheet_generator --full
python3 -m evaluation.geneval.evaluate --model pixelart_spritesheet_generator --full \
  --score-only --output-dir outputs/pixelart_spritesheet_generator/c500
```

[SRKay Man](../../tianyi/platforms/MUXI_C500/srkay_man/README.md)
uses the same 553 unmodified prompts and CPU seeds 42–594 on both platforms.
GenEval scores the two color categories with OpenCLIP ViT-L/14 and GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model srkay_man --full
```

[TCD-SDXL LoRA](../../tianyi/platforms/MUXI_C500/tcd_sdxl_lora_h1t/README.md)
uses all 553 prompts and device seeds 42–594. The FP16 pipeline generates
1024 × 1024 images in four TCD steps with guidance 0 and eta 0.3.
GenEval averages six category
accuracies and uses OpenCLIP ViT-L/14 with GELU for the two color categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tcd_sdxl_lora_h1t --full
```

[Vintedois Diffusion v0.2](../../tianyi/platforms/MUXI_C500/vintedois_diffusion_v0_2/README.md)
uses 30 Euler Ancestral steps on both platforms, the original 553 prompts
and device seeds 42–594. The two color tests use OpenCLIP ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vintedois_diffusion_v0_2 --full
```

To reproduce the same sampler on A100, copy the C500 request list into
a separate output directory and use the same Python entry point. The
standalone A100 entry defaults to 25 PNDM steps.

```sh
base="$PWD/outputs/vintedois_diffusion_v0_2/euler_a100"
out="$base/geneval553"
mkdir -p "$out"
(cd outputs/vintedois_diffusion_v0_2/geneval553_muxic500 && cp --parents requests.jsonl images/*/metadata.jsonl "$out/")
TIANYI_OUTPUT_DIR="$out" bash scripts/run_a100.sh a100-cu124-py310 python3 \
  -m tianyi.platforms.MUXI_C500.vintedois_diffusion_v0_2.infer --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model vintedois_diffusion_v0_2 --full --score-only --output-dir "$base"
```

[RainierMix V2.5](../../tianyi/platforms/MUXI_C500/rainier_mix/README.md)
uses all 553 prompts and CPU seeds 42–594. GenEval averages six category
accuracies and uses OpenCLIP ViT-L/14 with GELU for the two color categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rainier_mix --full
```

For a matched A100 run, use the [same entry point](../../tianyi/platforms/MUXI_C500/rainier_mix/infer.py)
and [configuration](../../tianyi/platforms/MUXI_C500/rainier_mix/config.json)
in the A100 image. Both runs use the corrected V2.5 checkpoint, 50 DDIM
steps, guidance 7.5 and FP32 VAE decoding. The original A100 preset uses
the Diffusers checkpoint, 20 PNDM steps and a device generator.

[CutAway](../../tianyi/platforms/MUXI_C500/cutaway/README.md) runs all 553
prompts with seeds 42–594. The C500 runner appends `, CutAway` once during
generation to match the full A100 run. GenEval scores the original captions
on CPU with [OpenCLIP ViT-L/14](https://huggingface.co/timm/vit_large_patch14_clip_224.openai)
and GELU for colors.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cutaway --full
```

[TrinArt Characters 19.2M](../../tianyi/platforms/MUXI_C500/trinart_characters/README.md)
uses all 553 prompts for the full benchmark. Both commands use seeds 42–594.
GenEval averages the six category accuracies. The C500 scorer uses OpenCLIP
ViT-L/14 with GELU for the two color categories, matching A100.

```sh
python3 evaluation/geneval/evaluate.py --model trinart_characters --full
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_characters --full
```

[Stable Diffusion 3.5 Large](../../tianyi/platforms/MUXI_C500/stable_diffusion_3_5_large/README.md)
uses 100 prompts by default. With `--full`, C500 generates and scores all 553
prompts. GenEval averages accuracy across six categories. The two color
categories use OpenCLIP 3.3.0 ViT-L/14 with GELU, as on A100.
Add `--score-only` to reuse images in
`outputs/stable_diffusion_3_5_large/geneval553_muxic500/`.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large --full
```

[BitDance-14B-16x on C500](../../tianyi/platforms/MUXI_C500/bitdance_14b_16x/README.md) uses two cards for generation and the first card for scoring. Select both cards in the [C500 setup](../../tianyi/platforms/MUXI_C500/README.md#setup). The first 100 prompts gave 79/80 single-object and 20/20 two-object successes, for a GenEval score of **0.99375** on C500 and **0.975** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bitdance_14b_16x
```

BitDance-14B-64x runs the publisher’s binary diffusion sampler for the same 100 prompts and seeds as A100. [BitDance inference](../../tianyi/platforms/MUXI_C500/bitdance_14b_64x/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bitdance_14b_64x
```

[FLUX.1-dev SRPO on C500](../../tianyi/platforms/MUXI_C500/rockerboo_flux_srpo/README.md) uses the BF16 transformer with 28 steps and guidance 3.5.
Run the first 100 prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rockerboo_flux_srpo
```

[SRPO Refine FP8 on C500](../../tianyi/platforms/MUXI_C500/srpo_refine_fp8/README.md)
uses the first 100 GenEval prompts with seeds 42–141. The evaluator generates
one 768 × 1024 image per prompt and runs Mask2Former on the C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model srpo_refine_fp8
```

Use the [paired A100 run](#srpo-refine-fp8-on-a100) to match the 25-step workflow.

[ERNIE-Image Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/ernie_image_q4_k_m/README.md)
uses the native prompt enhancer with seed 0 and generates 100 images with
seeds 42–141. The CPU detector scores each image against its original prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_q4_k_m
```

[ERNIE-Image Turbo Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/ernie_image_turbo_q4_k_m/README.md) scores the same 100 prompts as A100 with the native prompt enhancer enabled.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_turbo_q4_k_m
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unsloth_z_image_q8
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jayn7_z_image_q4_k_s
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrij_v17
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ip_adapter_sd15_text_prior
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zeta_chroma_dino_distance
```

[Leejet Z-Image-Turbo Q3_K on C500](../../tianyi/platforms/MUXI_C500/leejet_z_image_turbo_q3_k/README.md)
uses one card to generate 100 images and runs the detector on CPU.
The single-object score was 75/80 on both platforms. The two-object
score was 12/20 on C500 and 11/20 on A100. The category means were
**0.76875** and **0.74375**, respectively.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model leejet_z_image_turbo_q3_k
```

[Z-Image-Turbo Q4_K_S on C500](../../tianyi/platforms/MUXI_C500/jayn7_z_image_turbo_q4_k_s/README.md)
uses one card for generation and detection. On the first 100 prompts
with seeds 42–141, C500 scored 79/80 for single objects and 17/20 for
two objects. A100 scored 80/80 and 18/20. The category means were
**0.91875** on C500 and **0.95** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jayn7_z_image_turbo_q4_k_s
```

[Unsloth Z-Image-Turbo Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/unsloth_z_image_turbo_q4_k_m/README.md)
uses one card for generation and detection. On the first 100 prompts
with seeds 42–141, C500 scored 79/80 for single objects and 18/20 for
two objects. A100 scored 80/80 and 18/20. The category means were
**0.94375** on C500 and **0.95** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unsloth_z_image_turbo_q4_k_m
```

[Vantage Z-Image-Turbo Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/vantage_z_image_turbo_q4_k_m/README.md)
uses one card for generation and detection. On the first 100 prompts
with seeds 42–141, C500 scored 79/80 for single objects and 18/20 for
two objects. A100 scored 80/80 and 18/20. The category means were
**0.94375** on C500 and **0.95** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vantage_z_image_turbo_q4_k_m
```

[SD3.5 Large Photorealistic LoRA on C500](../../tianyi/platforms/MUXI_C500/sd35_large_photorealistic_lora/README.md)
uses 80 single-object and 20 two-object prompts. The [paired A100 run](#matching-c500-sampling-on-a100)
uses the same LoRA mapping and BF16 settings as C500.
Both runs use CPU seeds 42–141, 960 × 1280 pixels, 24 steps, guidance 4
and the negative prompt `(lowres, low quality, worst quality)`.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_photorealistic_lora
```

[Stable Diffusion 3.5 Large Q4_0 on C500](../../tianyi/platforms/MUXI_C500/sd35_large_q4_0/README.md) uses two cards for generation and the first for scoring. Set `HF_TOKEN` for the gated SD3.5 weights and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma. GenEval scores the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_q4_0
```

[SD3.5 Linear Red Light on C500](../../tianyi/platforms/MUXI_C500/sd35_linear_red_light/README.md)
uses the first 100 GenEval prompts without the example's trigger phrase.
One C500 generates the images with seeds 42 to 141. Mask2Former scores
them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_linear_red_light
```

[Stable Diffusion 3.5 Small Preview 1 on C500](../../tianyi/platforms/MUXI_C500/sd35_small_preview1/README.md)
uses the first 100 prompts and runs the detector on CPU. For a matched
A100 comparison, use BF16 and the [768 × 768 sampling settings](../../tianyi/platforms/MUXI_C500/sd35_small_preview1/config.json).
The original A100 runner uses FP16 at 1024 × 1024.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_small_preview1
```

[Stable Diffusion 3.5 Large Turbo F16 on C500](../../tianyi/platforms/MUXI_C500/sd35_large_turbo_f16/README.md)
uses four Euler steps, CFG 1 and CPU noise with seeds 42–141. GenEval
scores the first 100 prompts with the CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_turbo_f16
```

With four steps and CFG 1, A100 and C500 each scored 80/80 for single
objects and 17/20 for two objects. The mean category accuracy was **0.925**.

[TensorArt SD3.5 Large TurboX](../../tianyi/platforms/MUXI_C500/sd35_large_turbox/README.md)
generates one 768 × 1024 image per prompt. Run all 553 prompts with
`--full` or omit that flag for the first 100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_turbox --full
```

For a paired run, copy the full C500 output to
`outputs/sd35_large_turbox/c500/geneval553/` on A100. Use the
`a100-cu124-py310` profile to match Diffusers 0.36.0 and Transformers
4.51.3 on C500. Both devices use their own generators with seeds 42–594.
Score both sets on A100 and compare the mean accuracy over six categories.

```bash
model=sd35_large_turbox
base="$PWD/outputs/$model"
mkdir "$base/geneval553"
(cd "$base/c500/geneval553" && cp --parents requests.jsonl images/*/metadata.jsonl "$base/geneval553/")
TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m "tianyi.models.$model.infer" --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only --output-dir "$base/c500"
```

[Stable Diffusion 3.5 Medium Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/sd35_medium_q4_k_m/README.md) uses one card for generation and scoring. Set `MUXI_RENDER_DEVICE` and `HF_TOKEN` for the gated CLIP-G and VAE weights.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_medium_q4_k_m
```

[TwinFlow Z-Image-Turbo on C500](../../tianyi/platforms/MUXI_C500/twinflow_z_image_turbo/README.md) uses the native four-step UnifiedSampler for the 100 paired GenEval prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model twinflow_z_image_turbo
```

[Cine Aesthetic on C500](../../tianyi/platforms/MUXI_C500/mgwr_cine_aesthetic/README.md)
uses strength 0.8 and device seeds 42–141. Inference adds `mgwr/cine` to
each input. GenEval scores the original 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mgwr_cine_aesthetic
```

### FLUX Product Design on MetaX C500

[FLUX Product Design](../../tianyi/platforms/MUXI_C500/multimodalart_product_design/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_product_design
```

[QuantStack Qwen-Image-Distill Q6_K on C500](../../tianyi/platforms/MUXI_C500/quantstack_qwen_image_distill_q6_k/README.md) uses the shared 15-step Euler workflow and the same 100 prompts as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_qwen_image_distill_q6_k
```

SD VAE FT-EMA Original uses the same SD1.5 and OpenAI CLIP checkpoints as the
A100 replay. Both runs scored 0.61875 on the same 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_vae_ft_ema_original
```

SD VAE FT-MSE Original uses the same SD1.5, CLIP, and prompts. C500 scored
0.64375 and A100 scored 0.61875.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_vae_ft_mse_original
```

[Bonsai Image Binary 4B](../../tianyi/platforms/MUXI_C500/bonsai_image_binary_4b_gemlite/README.md)
uses the first 100 prompts with CPU seeds 42–141. The same CPU detector
accepted 80/80 single-object and 14/20 two-object images on each platform.
The mean category accuracy was **0.85** on A100 and C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_binary_4b_gemlite
```

[Bonsai Image Binary 4B with native GemLite](../../tianyi/platforms/MUXI_C500/bonsai_image_binary_4b_native_gemlite/README.md)
runs the 1-bit transformer with MetaX Triton. With the first 100 prompts
and CPU seeds 42–141, the CPU detector accepted 80/80 single-object and
14/20 two-object images on both A100 and C500. Both scored **0.85**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_binary_4b_native_gemlite
```

[Bonsai Image Ternary 4B](../../tianyi/platforms/MUXI_C500/bonsai_image_ternary_4b_gemlite/README.md)
uses the first 100 prompts and CPU seeds 42–141. The detector runs on C500.
Both platforms passed 79/80 single-object prompts and 14/20 two-object
prompts, for a mean category accuracy of 0.84375.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_ternary_4b_gemlite
```

Borderlands runs the same 100 prompts on both platforms with 50 PNDM steps
and a CPU seed generator. The C500 evaluator scores on CPU.
[Borderlands inference](../../tianyi/platforms/MUXI_C500/borderlands/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model borderlands
```

FLUX String Sandal uses the same 100 prompts and seed sequence on C500 and
A100. The C500 evaluator scores the generated images on CPU.
[String Sandal inference](../../tianyi/platforms/MUXI_C500/openfree_flux_string_sandal/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_string_sandal
```

[FLUX Paul Cézanne LoRA on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_paul_cezanne/README.md)
uses the first 100 prompts without adding the style trigger. Both platforms
use BF16, 512 × 512 images, 20 steps, guidance 3.5 and device seeds 42–141.
The CPU detector evaluates single-object and two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_paul_cezanne
```

[FLUX Van Gogh LoRA on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_van_gogh/README.md)
uses the original 100 GenEval prompts and device seeds 42 through 141.
The BF16 pipeline runs 20 steps at 512 × 512 with guidance 3.5. GenEval
scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_van_gogh
```

[FLUX Winslow Homer LoRA on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_winslow_homer/README.md)
uses the original 100 GenEval prompts and device seeds 42 through 141.
The BF16 pipeline runs 20 steps at 512 × 512 with guidance 3.5. GenEval
scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_winslow_homer
```

[How2Draw on C500](../../tianyi/platforms/MUXI_C500/glif_how2draw/README.md)
uses the first 100 GenEval prompts without the `How2Draw` trigger, as on A100.
The C500 generates one image per prompt with seeds 42–141. GenEval scores
the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model glif_how2draw
```

### Raena Qwen-Image on MetaX C500

The [Raena workflow](../../tianyi/platforms/MUXI_C500/raena_qwen_image/README.md)
runs the first 100 prompts at 1024 × 1408. Each prompt replaces the text in
node 7. Node 6 uses seeds 42–141, eight Euler steps and CFG 1.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model raena_qwen_image
```

### FLUX Icon Kit on C500

The [FLUX Icon Kit runner](../../tianyi/platforms/MUXI_C500/strangerzone_flux_icon_kit/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141.
It generates 1280 × 832 images in 30 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_icon_kit
```

[AWPortrait-FL on C500](../../tianyi/platforms/MUXI_C500/shakker_awportrait_fl/README.md)
uses the full BF16 model at 768 × 1024 with 24 steps and guidance 3.5.
The [paired A100 run](#matching-c500-sampling-on-a100) uses the first 100
GenEval prompts and CPU seeds 42 through 141. GenEval scores the images
on CPU. The original A100 example uses FP16, a float32 VAE, and 28 steps
at 1024 × 1024.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_fl
```

[Shakker FLUX Add Details on C500](../../tianyi/platforms/MUXI_C500/shakker_flux_add_details/README.md)
uses the first 100 prompts unchanged and CPU seeds 42 through 141. The
adapter is fused at strength 1.0. One C500 generates the 768 × 1024 images
in 24 steps and scores them with GenEval.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_add_details
```

[Shakker FLUX AntiBlur on C500](../../tianyi/platforms/MUXI_C500/shakker_flux_antiblur/README.md)
uses the first 100 prompts unchanged with CPU seeds 42 to 141. One C500
generates 768 × 1024 images in 24 steps with the LoRA fused at strength 1.5
and scores them with GenEval.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_antiblur
```

[Shakker FLUX Dark Fantasy on C500](../../tianyi/platforms/MUXI_C500/shakker_flux_dark_fantasy/README.md)
uses strength 0.8 for the first 100 GenEval prompts and seeds 42 to 141
on both platforms. The C500 evaluator scores the generated images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_dark_fantasy
```

[Shakker FLUX Live 3D on C500](../../tianyi/platforms/MUXI_C500/shakker_flux_live_3d/README.md)
uses the first 100 prompts unchanged, with CPU seeds 42 to 141. The BF16
pipeline fuses the adapter at strength 1.1 and generates 1024 × 1024 images
in 24 steps with guidance 3.5. GenEval checks the objects on CPU.
To score existing images in the default output directory, run

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_live_3d --score-only
```

[FLUX Isometric Skeumorphic 3D on C500](../../tianyi/platforms/MUXI_C500/flux_isometric_skeumorphic/README.md)
uses the first 100 GenEval prompts and seeds 42–141. Each 512 × 512 image
takes 20 steps with guidance 3.5. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_isometric_skeumorphic
```

[FLUX Isometric 3D on C500](../../tianyi/platforms/MUXI_C500/strangerzone_flux_isometric_3d/README.md)
uses the first 100 GenEval prompts unchanged on both platforms, with seeds
42 to 141. Scoring runs on CPU for C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_isometric_3d
```

### Shakker FilmPortrait on C500

The [FilmPortrait runner](../../tianyi/platforms/MUXI_C500/shakker_film_portrait/README.md)
adds the author's film photography phrase to the first 100 prompts. It
fuses the LoRA at 0.9 and uses CPU seeds 42–141. GenEval checks the
768 × 1024 images against the original object descriptions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_film_portrait
```

[Shakker FLUX Vector Journey on C500](../../tianyi/platforms/MUXI_C500/shakker_flux_vector_journey/README.md)
adds the author's trigger phrase during generation. The BF16 pipeline
fuses the adapter at strength 1.0 and generates 768 × 1024 images in 24
steps with guidance 3.5. GenEval checks the objects in the original 100
prompts on CPU.
To score existing images in the default output directory, run

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_vector_journey --score-only
```

### FLUX Sketch Smudge on C500

The [FLUX Sketch Smudge runner](../../tianyi/platforms/MUXI_C500/strangerzone_flux_sketch_smudge/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141.
It generates 1280 × 832 images in 30 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_sketch_smudge
```

[In-Context LoRA Couple Profile on C500](../../tianyi/platforms/MUXI_C500/in_context_lora_couple_profile/README.md)
uses CPU seeds 42–141 and generates one 2048 × 1024 image per prompt in
20 steps. GenEval averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model in_context_lora_couple_profile
```

Hanbok FLUX LoRA uses the same first 100 GenEval prompts and seeds on C500
and A100, with scoring on CPU for C500.
[Hanbok inference](../../tianyi/platforms/MUXI_C500/flux_hanbok_lora/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_hanbok_lora
```

### FLUX.1 Turbo Alpha on C500

The [FLUX.1 Turbo Alpha runner](../../tianyi/platforms/MUXI_C500/flux_turbo_alpha/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141.
It fuses the LoRA at strength 1.0 and generates 1024 × 1024 images in
8 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_turbo_alpha
```

Flex.1-alpha uses the same ComfyUI workflow, first 100 GenEval prompts and
seeds on both platforms. The C500 evaluator scores on CPU.
[Flex.1-alpha inference](../../tianyi/platforms/MUXI_C500/flex_1_alpha/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flex_1_alpha
```

### Canopus UltraRealism 2.0 on C500

The [Canopus UltraRealism 2.0 runner](../../tianyi/platforms/MUXI_C500/canopus_flux_ultrarealism_2/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141.
It generates 1024 × 1024 images in 50 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model canopus_flux_ultrarealism_2
```

### FLUX Korea Palace on C500

The [Korea Palace runner](../../tianyi/platforms/MUXI_C500/openfree_flux_korea_palace/README.md)
generates 1024 × 1024 images from the first 100 prompts with CPU seeds
42–141. GenEval scores both object groups on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_korea_palace
```

### Silicon29

[Silicon29 on C500](../../tianyi/platforms/MUXI_C500/silicon29/README.md)
uses the first 100 prompts with CPU seeds 42–141.
DPM++ 2M uses guidance 13 and 42 steps at 512 × 512.
The second pass doubles the latent resolution and runs another 42 steps
at strength 0.5 to produce a 1024 × 1024 image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model silicon29
```

### Juggernaut X v10 on C500

Use the [FP16 checkpoint and Karras preset](../../tianyi/platforms/MUXI_C500/juggernaut_x_v10/README.md).
The first 100 prompts run at 832 × 1216 with 35 DPM++ 2M steps, guidance 5
and CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_x_v10
```

### LongCat-Image on MetaX C500

[LongCat-Image](../../tianyi/platforms/MUXI_C500/longcat_image/README.md)
rewrites each of the first 100 prompts during inference. Sampling uses
1344 × 768 images, 50 steps, guidance 4 and CPU seeds 42–141.
Scoring uses the original GenEval object labels.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longcat_image
```

### SomethingV2.2

[SomethingV2.2 on C500](../../tianyi/platforms/MUXI_C500/something_v2_2/README.md)
uses the first 100 prompts with CPU seeds 42–141.
DPM++ 2M Karras runs for 20 steps at 456 × 592 with guidance 7.
The second pass enlarges the latent by 1.65 and refines it for 12 steps
at strength 0.53. The final image measures 752 × 976 pixels.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model something_v2_2
```

### moeFussion v3.0.0

[moeFussion v3.0.0](../../tianyi/platforms/MUXI_C500/moefussion_v3/README.md)
uses all 553 original prompts and seeds 42–594.
The sampler uses the seed from each request.
The C500 evaluator uses Mask2Former and OpenCLIP ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model moefussion_v3 --full
```

Use [ComfyUI v0.37.0](https://github.com/Comfy-Org/ComfyUI/tree/73c9bad4d21e7addbe1d13bc92eee0f1431b017d)
on both hosts. The commands below use the original A100 workflow, including
its negative prompt, and pin the A100 server to the same revision as C500.
Make the C500 outputs available on the A100 host. Copy only the requests
and labels for generation, then score both sets with the A100 evaluator.

```bash
base="$PWD/outputs/moefussion_v3"
c500="$base/geneval553_muxic500"
a100="$base/a100/geneval553"
mkdir -p "$a100" "$base/c500/geneval553"
(cd "$c500" && cp --parents requests.jsonl images/*/metadata.jsonl "$a100")
mkdir -p "$a100/ComfyUI"
curl -fsSL https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/73c9bad4d21e7addbe1d13bc92eee0f1431b017d |
  tar -xz --strip-components=1 -C "$a100/ComfyUI"
TIANYI_OUTPUT_DIR="$a100" bash scripts/run_a100.sh a100-cu124-ltx \
  env TIANYI_COMFY_ROOT=/outputs/ComfyUI PYTHONPATH=/outputs/ComfyUI \
  python3 -m tianyi.platforms.MUXI_C500.moefussion_v3.infer \
  --requests /outputs/requests.jsonl

cp -r "$c500/images" "$base/c500/geneval553/"
for side in a100 c500; do
  python3 -m evaluation.geneval.evaluate --model moefussion_v3 --full \
    --score-only --output-dir "$base/$side"
done
```

### Anything F222 Elysium

[Anything F222 Elysium](../../tianyi/platforms/MUXI_C500/anything_f222_elysium/README.md)
uses 20 Euler steps, guidance 7 and a 512 × 768 canvas. The CPU detector
scores the first 100 GenEval prompts. The positive prompt uses the penultimate
CLIP layer. The empty negative prompt uses the default layer.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_f222_elysium
~~~

### Gf_style on C500

[Gf_style](../../tianyi/platforms/MUXI_C500/gf_style/README.md) uses DDIM with
guidance 7 and a second pass at strength 0.7. The C500 detector scores the
first 100 prompts with seeds 42–141. GenEval averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gf_style
```

### Gf_style2

[Gf_style2](../../tianyi/platforms/MUXI_C500/gf_style2/README.md)
uses all 553 prompts with CPU seeds 42–594. Each image takes 30 DPM++ SDE
Karras steps at 768 × 768 with guidance 5. GenEval averages the accuracy of
the six categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gf_style2 --full
```

### Robo Diffusion 2 Base

[Robo Diffusion 2 Base](../../tianyi/platforms/MUXI_C500/robo_diffusion_2_base/README.md)
uses the first 100 prompts with CPU seeds 42–141 and an empty negative
prompt. Both hosts use 32 Euler steps, guidance 5 and 512 × 512 images.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model robo_diffusion_2_base
~~~

The original A100 defaults are 50 steps and guidance 7.5. For a matched
[A100 run](#comparing-the-same-inference-entry-on-a100), set
`model=robo_diffusion_2_base` and use the same eager CLIP encoder.

### Yayoi Mix v2.8 beta on C500

The [Yayoi Mix runner](../../tianyi/platforms/MUXI_C500/yayoi_mix/README.md)
generates 553 images with seeds 42–594. GenEval uses Mask2Former for object
detection and OpenCLIP ViT-L/14 with GELU for color matching. The overall
score is the mean of the six category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yayoi_mix --full
```

### FLUX.1 Lite 8B

[FLUX.1 Lite 8B](../../tianyi/platforms/MUXI_C500/flux_lite_8b/README.md)
uses the first 100 prompts, CPU seeds 42–141, 28 steps and guidance 3.5.
The CPU detector scores one 1024 × 1024 image per prompt.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lite_8b
~~~

The original A100 loader uses FP16 with FP32 VAE decoding. For a matched
[A100 run](#comparing-the-same-inference-entry-on-a100), set
`model=flux_lite_8b` to use the same single-card BF16 pipeline on both hosts.

### Midjourney Mix on C500

The [Midjourney Mix runner](../../tianyi/platforms/MUXI_C500/strangerzone_flux_midjourney_mix/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The runner adds the `midjourney mix,` prefix automatically.
It generates 768 × 1024 images in 20 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_midjourney_mix
```

### FLUX Ghibli Cartoon LoRA

[FLUX Ghibli Cartoon](../../tianyi/platforms/MUXI_C500/strangerzone_flux_ghibli_cartoon/README.md)
uses the first 100 prompts without a style prefix. The CPU detector scored
80/80 single-object images on both cards and 17/20 two-object images on
A100 versus 18/20 on C500. Mean category accuracy was 0.925 and 0.950.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_ghibli_cartoon
~~~

The original A100 entry uses 28 steps at 1024 × 1024 with FP16 and FP32
VAE decoding. To repeat the [paired run](#comparing-the-same-inference-entry-on-a100),
set `model=strangerzone_flux_ghibli_cartoon` on both hosts. This runs the
same BF16 pipeline at 1280 × 832 with 30 steps and guidance 3.5.

### FLUX Super Realism on C500

The [FLUX Super Realism runner](../../tianyi/platforms/MUXI_C500/strangerzone_flux_super_realism/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The runner adds the `Super Realism,` prefix automatically.
It generates 1024 × 1024 images in 28 steps with guidance 6.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_super_realism
```

### Shakker FLUX Depth ControlNet on C500

Use the first 100 [COCO references](coco_val2014.jsonl) and seeds 42–141 on
both hosts. Each runner estimates depth from the RGB images with DPT Hybrid
MiDaS and eager attention. ControlNet runs at 512 × 512 for 24 steps with
guidance 3.5 and control strength 0.5.

On C500, run the [Shakker Depth evaluation](../../tianyi/platforms/MUXI_C500/shakker_flux_controlnet_depth/README.md#evaluation).
On A100, run the following command from the repository root on the `main` branch.

~~~sh
python3 -m evaluation.geneval.evaluate --model shakker_flux_controlnet_depth
~~~

Compare the mean of the two category accuracies, using 80 single-object
and 20 two-object prompts.

### Full COCO comparison on A100

For the models below, the A100 preset lists only the first 100 references.
Run the C500 command with `--full` and copy its output directory to
`outputs/<model>/c500/geneval553/` on the A100 host. Choose the matching
model and profile, then run the same inference module on the 553 inputs.

| Model | A100 profile |
| --- | --- |
| `ip_composition_adapter_sdxl` | `a100-cu124-py310` |
| `shakker_flux_union_canny` | `a100-cu124-py310` |
| `control_lora_depth_128_sdxl` | `a100-cu124-ltx` |
| `t2i_adapter_pidinet_sdxl` | `a100-cu124-pidinet` |

```bash
model=control_lora_depth_128_sdxl
profile=a100-cu124-ltx
base="$PWD/outputs/$model"
mkdir "$base/geneval553"
(
  cd "$base/c500/geneval553" || exit 1
  cp -R --parents requests.jsonl references images/*/metadata.jsonl "$base/geneval553/"
)
requests=(requests.jsonl)
if [[ "$model" == shakker_flux_union_canny ]]; then
  requests=(requests-model.jsonl requests-sequential.jsonl)
  cp "$base/c500/geneval553/"requests-{model,sequential}.jsonl "$base/geneval553/"
fi
for file in "${requests[@]}"; do
  TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh "$profile" \
    python3 -m "tianyi.platforms.MUXI_C500.$model.infer" --requests "/outputs/$file"
done
```

Score both runs on A100. Each `geneval_metrics.json` reports the six
category accuracies and their mean.

```bash
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only --output-dir "$base/c500"
```

#### XLabs FLUX IP-Adapter

For `xlabs_flux_ip_adapter`, the A100 preset also has only 100 references.
After the [full C500 run](#xlabs-flux-ip-adapter-on-metax-c500), copy
`requests.jsonl`, `references/` and `images/*/metadata.jsonl` from
`outputs/xlabs_flux_ip_adapter/geneval553_muxic500/` into a fresh
`outputs/xlabs_flux_ip_adapter/a100/` on A100. Preserve the directory
structure so each seed uses the same reference image.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/xlabs_flux_ip_adapter/a100" \
  bash tianyi/models/xlabs_flux_ip_adapter/run.sh --requests /outputs/requests.jsonl
```

Copy the completed `a100/` directory back under `outputs/xlabs_flux_ip_adapter/`
on C500. Use the same GenEval scorer for both sets of 553 images.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_ip_adapter \
  --full --score-only --output-dir outputs/xlabs_flux_ip_adapter/a100
```

### Comparing the same inference entry on A100

For models that link to this section, set `model` to the directory name
on both hosts. Copy `requests.jsonl` and `images/*/metadata.jsonl` from
`outputs/$model/geneval100_muxic500/` to a fresh `outputs/$model/a100/`
directory on the A100 host. Keep the subdirectories and run the same
inference module in the A100 image.

~~~sh
model=anything_f222_elysium
TIANYI_OUTPUT_DIR="$PWD/outputs/$model/a100" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
~~~

Copy the A100 output directory back to the C500 host and score both sets
of images with the same CPU detector.

~~~sh
model=anything_f222_elysium
python3 -m evaluation.geneval.evaluate_MUXIC500 --model "$model" \
  --score-only --output-dir "outputs/$model/a100"
~~~

### RealVisXL v5.0

[RealVisXL v5.0](../../tianyi/platforms/MUXI_C500/realvis_xl_v5_0/README.md)
uses all 553 GenEval prompts with CPU seeds 42–594. Each 1024 × 1024 image
uses 50 DPM++ 2M Karras steps and guidance 7. The overall score averages
six category accuracies. The color tests use OpenCLIP ViT-L/14 with GELU.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v5_0 --full
~~~

For an A100 comparison, copy `requests.jsonl` and `images/*/metadata.jsonl`
from `outputs/realvis_xl_v5_0/geneval553_muxic500/` to an empty
`outputs/realvis_xl_v5_0/geneval553/` on A100, preserving the subdirectories.
Run the same [inference module](../../tianyi/platforms/MUXI_C500/realvis_xl_v5_0/infer.py)
on both hosts. The original A100 launcher uses 25 Euler a steps.

~~~sh
TIANYI_OUTPUT_DIR="$PWD/outputs/realvis_xl_v5_0/geneval553" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m tianyi.platforms.MUXI_C500.realvis_xl_v5_0.infer --requests /outputs/requests.jsonl
python3 evaluation/geneval/evaluate.py --model realvis_xl_v5_0 --full --score-only
~~~

To score the C500 images with the same detector on A100, copy the complete
C500 run to `outputs/realvis_xl_v5_0/c500/geneval553/` on that host.

~~~sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v5_0 --full --score-only \
  --output-dir outputs/realvis_xl_v5_0/c500
~~~

### Playground v2.5

[Playground v2.5](../../tianyi/platforms/MUXI_C500/playground_v2_5/README.md)
uses the first 100 prompts with device seeds 42–141, 50 DPM++ 2M Karras
steps and guidance 3. The CPU detector scores 80 single-object prompts
and 20 two-object prompts. GenEval averages the two accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_5
~~~

### Diffusion-DPO SDXL

[Diffusion-DPO SDXL](../../tianyi/platforms/MUXI_C500/dpo_sdxl_text2image_v1/README.md)
generates the first 100 prompts at 1024 × 1024 with 50 Euler steps,
guidance 5 and CPU seeds 42–141. GenEval scores the resized 512 × 512
images and averages the single-object and two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dpo_sdxl_text2image_v1
~~~

### FLUX Handwriting on C500

The [FLUX Handwriting runner](../../tianyi/platforms/MUXI_C500/fofr_flux_handwriting/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The runner adds the `HWRIT handwriting,` prefix automatically.
It generates 512 × 512 images in 20 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_flux_handwriting
```

### FLUX.1 Dev scaled FP8 on C500

The [C500 entry point](../../tianyi/platforms/MUXI_C500/flux_dev_scaled_fp8/README.md)
runs the A100 workflow on the first 100 prompts with seeds 42 through 141.
The detector scores the images on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_scaled_fp8
```

### Chroma Unlocked v50 Q8_0 on C500

[Chroma Unlocked inference](../../tianyi/platforms/MUXI_C500/chroma_unlocked_v50_q8_0/README.md)
uses the same 100 prompts, CPU seeds 42–141 and empty negative prompt as
A100. GenEval accepted 77 of 80 single-object images and 15 of 20
two-object images on C500, for a mean category accuracy of 0.85625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma_unlocked_v50_q8_0
```

### AB4.5 on C500

[AB4.5](../../tianyi/platforms/MUXI_C500/ab4_5/README.md) uses the first 100
GenEval prompts and CPU seeds 42–141. The paired runs use guidance 13 and
the author's negative prompt on both platforms. GenEval scores the images on
CPU and averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ab4_5
```

### SPARK Chroma V1 on C500

[SPARK Chroma V1](../../tianyi/platforms/MUXI_C500/spark_chroma_v1/README.md)
uses the same ComfyUI workflow and CPU seeds 42–594 as A100. The full
run generates one image per prompt and averages accuracy across all six
GenEval categories. Both color tests use OpenCLIP ViT-L/14 with GELU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spark_chroma_v1 --full
```

The [A100 example](../../tianyi/models/spark_chroma_v1/README.md) scores
100 prompts by default. For a 553-prompt comparison, copy the C500
`geneval553_muxic500/images` directory to
`outputs/spark_chroma_v1/c500/geneval553/images` on the A100 host.
Generate the A100 images and score both sets there.

```sh
python3 -m evaluation.geneval.evaluate --model spark_chroma_v1 --full
python3 -m evaluation.geneval.evaluate --model spark_chroma_v1 --full \
  --score-only --output-dir outputs/spark_chroma_v1/c500
```

### SPARK Chroma Preview on C500

The evaluator uses the frozen first 100 GenEval prompts and the same
sampling parameters as A100. [Inference setup](../../tianyi/platforms/MUXI_C500/spark_chroma_preview/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spark_chroma_preview
```

### Ton618 Only Stickers on C500

The [Ton618 Only Stickers runner](../../tianyi/platforms/MUXI_C500/prithiv_flux_ton618_stickers/README.md)
adds `Only Sticker,` to the first 100 GenEval prompts and uses CPU seeds 42–141.
It generates 1024 × 1024 images in 28 steps with guidance 3.5. The CPU scorer
reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_stickers
```

### FLUX Coloring Book on C500

The [FLUX Coloring Book runner](../../tianyi/platforms/MUXI_C500/prithiv_flux_coloring_book/README.md)
adds `Coloring Book,` to the first 100 GenEval prompts and uses CPU seeds 42–141.
It generates 1024 × 1024 images in 28 steps with guidance 3.5. The CPU scorer
reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_coloring_book
```

### FLUX Product Ad Backdrop on C500

[Product Ad Backdrop](../../tianyi/platforms/MUXI_C500/prithiv_flux_product_ad_backdrop/README.md)
uses the first 100 prompts and scores the images on CPU. For the same
comparison on A100, use the [BF16 pipeline and 768 × 1024 settings](../../tianyi/platforms/MUXI_C500/prithiv_flux_product_ad_backdrop/config.json).
The archived A100 runner used FP16 at 1024 × 1024 with FP32 VAE decoding.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_product_ad_backdrop
```

### FLUX Fashion Hut Modeling on C500

The [Fashion Hut runner](../../tianyi/platforms/MUXI_C500/prithiv_flux_fashion_hut/README.md)
uses the first 100 prompts and scores the images on CPU. For a matched A100
comparison, use the same [BF16 pipeline and sampling settings](../../tianyi/platforms/MUXI_C500/prithiv_flux_fashion_hut/config.json)
on both devices. The original A100 runner uses FP16 with FP32 VAE decoding.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_fashion_hut
```

### FLUX Logo Design on C500

The [Logo Design runner](../../tianyi/platforms/MUXI_C500/prithiv_flux_logo_design/README.md)
generates 1024 × 1024 images from the first 100 GenEval prompts using CPU
seeds 42–141, 50 steps and guidance 3.5. GenEval averages the two category
accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_logo_design
```

### OpenFLUX.1 FP8 on C500

OpenFLUX.1 FP8 evaluates the frozen 100 prompts at 1024 × 1024 with the
same graph, negative prompt and seeds as A100.
[OpenFLUX.1 inference](../../tianyi/platforms/MUXI_C500/openflux_1_fp8/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openflux_1_fp8
```

### Krea 2 Turbo on C500

The evaluator generates 1024 × 1024 images for the frozen 100 prompts
with eight steps, guidance 0 and CPU seeds 42–141.
[Krea 2 Turbo inference](../../tianyi/platforms/MUXI_C500/krea_2_turbo/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_turbo
```

### Kandinsky 2.2 Prior on C500

[Kandinsky 2.2 Prior](../../tianyi/platforms/MUXI_C500/kandinsky_2_2_prior/README.md)
uses 50 UnCLIP prior steps and 100 DDPM decoder steps per prompt. GenEval
runs Mask2Former on C500 and averages single-object and two-object accuracy
over the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kandinsky_2_2_prior
```

### Diroverflo FLUX.2 Klein 9B on C500

[Diroverflo](../../tianyi/platforms/MUXI_C500/diroverflo_flux_klein_9b/README.md)
generates one image per prompt with CPU seeds 42–141. Mask2Former runs
on C500 and scores the 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model diroverflo_flux_klein_9b
```

### Ponpoke FLUX.2-klein-4B on C500

[Set up the Ponpoke 4B encoder](../../tianyi/platforms/MUXI_C500/ponpoke_flux2_klein_4b_text_encoder/README.md)
before running GenEval100. The archived runs matched all 80 single-object
prompts. A100 matched 18 of 20 two-object prompts and C500 matched 17,
giving mean category accuracies of 0.950 and 0.925.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ponpoke_flux2_klein_4b_text_encoder
```

### Ponpoke FLUX.2-klein-9B on C500

The evaluator uses the frozen 100 prompts with four steps and guidance 1
at 1024 × 1024. [Ponpoke text encoder inference](../../tianyi/platforms/MUXI_C500/ponpoke_flux2_klein_9b_text_encoder/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ponpoke_flux2_klein_9b_text_encoder
```

### Krea 2 Retroanime on C500

Krea 2 Retroanime evaluates the frozen 100 prompts using the published
LoRA, eight steps, guidance 0 and the same CPU seeds as A100.
[Retroanime inference](../../tianyi/platforms/MUXI_C500/krea_2_retroanime/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_retroanime
```

### FLUX Dev Panorama LoRA 2 on C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/flux_dev_panorama_2/README.md)
uses the first 100 prompts as written, with CPU seeds 42–141. It scores the
images on the same C500 card and reports the mean of the single-object and
two-object accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_panorama_2
~~~

### FLUX Tarot v1 on C500

The [Tarot v1 runner](../../tianyi/platforms/MUXI_C500/multimodalart_flux_tarot/README.md)
uses the first 100 prompts unchanged. The CPU scorer averages single-object
and two-object accuracy. For a matched A100 run, use the same
[768 × 1024 settings](../../tianyi/platforms/MUXI_C500/multimodalart_flux_tarot/config.json)
on both cards. The original A100 configuration uses 512 × 768.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_flux_tarot
~~~

### FLUX Fusion DS v0 FP8 on C500

The [C500 inference script](../../tianyi/platforms/MUXI_C500/flux_fusion_ds_v0_fp8/README.md)
uses eight FlowMatch Euler steps at 1536 × 1536 with guidance 3.5.
Generate one image per prompt with CPU seeds 42–141 and score the first 100 images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_fusion_ds_v0_fp8
```

### FLUX.1 Merged on C500

The evaluator uses the frozen first 100 GenEval prompts with the same four
steps, 1184 × 880 dimensions and seed sequence as A100.
[FLUX.1 Merged inference](../../tianyi/platforms/MUXI_C500/flux_1_merged/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_merged
```

### Ideogram 4 Arcane Style LoRA on C500

The evaluator runs the first 100 GenEval prompts at 512 × 512 with seeds
42–141 and scores the generated images on C500.
[Inference setup](../../tianyi/platforms/MUXI_C500/ideogram_4_arcane_lora/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_arcane_lora
```

### Runway Stable Diffusion v1.5 on C500

The evaluator runs the first 100 GenEval prompts at 512 × 512 using 50
PNDM steps, guidance 7.5, and CPU seeds 42–141. [Inference setup](../../tianyi/platforms/MUXI_C500/runway_stable_diffusion_v1_5/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model runway_stable_diffusion_v1_5
```

The C500 run uses the CLIP text encoder bundled with the SD 1.5 snapshot.
It matched the [A100 run](https://github.com/ACA-Lab/Tianyi/tree/91023200c91ef9348a49a8e7e2a6abcad3d0fb2e3891523e1f35fc5006c33c52/tianyi/models/runway_stable_diffusion_v1_5)
on all 100 prompts. Both runs passed 77 of 80 single-object prompts and
7 of 20 two-object prompts. GenEval averages the two accuracies for an
overall score of **0.65625**.

[SvenN SDXL Emoji on C500](../../tianyi/platforms/MUXI_C500/svenn_sdxl_emoji/README.md)
uses the UNet adapter at strength 0.8, the first 100 prompts and CPU seeds
42–141. Each image uses 50 Euler steps and guidance 7.5 at 512 × 512.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svenn_sdxl_emoji
```

[Simple Vector Flux v2 on C500](../../tianyi/platforms/MUXI_C500/simple_vector_flux/README.md)
uses FlowMatch Euler and LoRA strength 1.0. Both platforms use the first
100 unmodified prompts and device seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model simple_vector_flux
```

### Seawolf K9 on C500

The [K9 runner](../../tianyi/platforms/MUXI_C500/seawolf_flux_k9/README.md)
uses 28 FlowMatch Euler steps at 1024 × 1024 with guidance 3.5 and FP32
VAE decoding. GenEval pairs the first 100 prompts with CPU seeds 42–141
and reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seawolf_flux_k9
```

[seawolf2357 FLUX LoRA on C500](../../tianyi/platforms/MUXI_C500/seawolf2357_flux_lora/README.md)
uses the same 100 prompts and seeds as A100. C500 scored 0.91875.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seawolf2357_flux_lora
```

[FLUX Coloring Book LoRA on C500](../../tianyi/platforms/MUXI_C500/renderartist_flux_coloring_book/README.md)
uses the same 100 prompts and seeds as A100. Both runs scored 0.89375.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_coloring_book
```

[Retro Comic Flux v2 on C500](../../tianyi/platforms/MUXI_C500/renderartist_flux_retro_comic/README.md)
uses all 553 original prompts and device seeds 42–594 with `--full`.
Use DEIS with flow prediction, flow sigmas and LoRA strength 0.8 on both
platforms. These settings override the A100 launcher's defaults.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_retro_comic --full
```

For a paired run, copy the C500 output directory to
`outputs/renderartist_flux_retro_comic/c500/geneval553/` on A100.
Run the same DEIS module there, then score both sets on A100.

```bash
model=renderartist_flux_retro_comic
base="$PWD/outputs/$model"
mkdir "$base/geneval553"
(cd "$base/c500/geneval553" && cp --parents requests.jsonl images/*/metadata.jsonl "$base/geneval553/")
TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only --output-dir "$base/c500"
```

[Toy Box Flux v2 on C500](../../tianyi/platforms/MUXI_C500/renderartist_flux_toy_box/README.md)
uses FlowMatch Euler and the first 100 prompts with device seeds 42–141.
Both A100 and C500 use the original prompts and LoRA strength 0.8.
Each scored 79/80 on single objects and 19/20 on two objects, for a
mean category accuracy of **0.96875**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_toy_box
```

[Juggernaut Z-Image V1 on C500](../../tianyi/platforms/MUXI_C500/juggernaut_z_image/README.md)
uses the frozen 100 prompts and seeds with the same ComfyUI workflow as A100.
C500 scored 0.975.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_z_image
```

[Beyond Reality Super Z-Image 3.0 on C500](../../tianyi/platforms/MUXI_C500/beyond_reality_z_image/README.md)
uses the same 100 prompts and seeds 42–141 as A100. CPU GenEval accepted
80 of 80 single-object images and 18 of 20 two-object images on C500.
The mean of the two category scores was 0.950 on C500 and 0.925 on A100.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model beyond_reality_z_image
```

[UltraFlux-v1 on C500](../../tianyi/platforms/MUXI_C500/ultraflux_v1/README.md)
uses the first 100 prompts with the author inference pipeline and CPU seeds.
Both platforms scored 0.89375.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ultraflux_v1
```

### Z-Image De-Turbo on MetaX C500

The evaluator uses the same first 100 GenEval prompts as A100 and reports
mean accuracy across the single-object and two-object categories.
[Inference setup](../../tianyi/platforms/MUXI_C500/z_image_de_turbo/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_de_turbo
```

### Nunchaku 0.3.1 FLUX.1-dev on C500

The [INT4 runner](../../tianyi/platforms/MUXI_C500/nunchaku_031_flux1_dev/README.md)
generates one 768 × 768 image for each of the first 100 prompts, with device
seeds 42–141. Both platforms passed 78/80 single-object prompts. C500 passed
16/20 two-object prompts and A100 passed 17/20. Averaging the two category
accuracies gives 0.8875 on C500 and 0.9125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_031_flux1_dev
```

### Nunchaku Qwen-Image INT4 R32 on C500

This run uses the first 100 GenEval prompts and seeds 42–141 with the packed
INT4 R32 transformer. The CPU detector scores the single-object and
two-object categories. [Inference and weights](../../tianyi/platforms/MUXI_C500/nunchaku_qwen_image/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_qwen_image
```

### ResAdapter v1 SDXL on C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/resadapter_v1_sdxl/README.md)
generates one image per prompt for the first 100 prompts with CPU seeds
42–141. The detector runs on the same C500 card. Both A100 and
C500 passed 79/80 single-object prompts and 13/20 two-object prompts.
The mean of the category accuracies was **0.81875**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model resadapter_v1_sdxl
~~~

### Open Genmoji on C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/open_genmoji/README.md)
uses the Diverse Emoji LoRA at 160 × 160. Both platforms pass the first
100 prompts unchanged and score the 80 single-object and 20 two-object
images with the GPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_genmoji
```

### Qwen-Image Anime IRL LoRA on C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/qwen_image_anime_irl_lora/README.md)
uses the first 100 prompts without adding the LoRA trigger and scores them
on the same card. Both A100 and C500 reached a category mean of 0.975.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_anime_irl_lora
~~~

### Unsloth Qwen-Image-2512 Q4_K_M on C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/unsloth_qwen_image_2512_q4_k_m/README.md)
generates one image for each of the first 100 prompts with seeds 42–141.
Mask2Former runs on the CPU. It accepted 80 of 80 single-object images
and 18 of 20 two-object images. The mean of the two category accuracies
was **0.95**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unsloth_qwen_image_2512_q4_k_m
~~~

### Wuli Qwen-Image-2512 Turbo 2-step on C500

The [2-step runner](../../tianyi/platforms/MUXI_C500/wuli_qwen_image_2512_turbo_2step/README.md)
loads Wuli's BF16 V1.0 adapter. On the first 100 prompts with CPU seeds 42–141,
the GenEval category mean was 0.91875 on C500 and 0.89375 on A100.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuli_qwen_image_2512_turbo_2step
~~~

### Wuli Qwen-Image-2512 Turbo 4-step on C500

The [Wuli 4-step runner](../../tianyi/platforms/MUXI_C500/wuli_qwen_image_2512_turbo_4step/README.md)
uses the BF16 V3.0 adapter and CPU seeds 42–141. Both platforms scored
1.0 across the first 100 prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuli_qwen_image_2512_turbo_4step
~~~

### NVIDIA Qwen-Image-Flash on C500

Run the first 100 prompts with seeds 42–141 and score the images on C500.
The detector accepted 79 of 80 single-object images and all 20 two-object
images. The mean category accuracy was **0.99375**.
[Inference and weights](../../tianyi/platforms/MUXI_C500/qwen_image_flash/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_flash
```

### UniDiffuser v1 on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/unidiffuser_v1/README.md)
uses the same empty negative prompt and CPU seeds as A100. On the first 100
GenEval prompts, C500 scored 73/80 for single objects and A100 scored 71/80.
Both scored 9/20 for two objects. The mean category accuracy was **0.68125**
on C500 and **0.66875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unidiffuser_v1
```

### Xynon Experimental12b on MetaX C500

The [Experimental12b runner](../../tianyi/platforms/MUXI_C500/xynon_experimental12b/README.md)
uses the checkpoint's embedded VAE. On the first 100 GenEval prompts, both
A100 and C500 scored 72/80 for single objects and 10/20 for two objects,
giving a mean category accuracy of **0.700**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xynon_experimental12b
```

### Anything V3.0 from xiaolxl on MetaX C500

Use [anything_v3_xiaolxl](../../tianyi/platforms/MUXI_C500/anything_v3_xiaolxl/README.md)
to select the checkpoint from the xiaolxl collection. On GenEval, both
platforms scored 76/80 on single objects. C500 scored 9/20 on two objects
and A100 scored 10/20, for category means of **0.700** and **0.725**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3_xiaolxl
```

### UnfilteredAI NSFW-gen on MetaX C500

The [NSFW-gen runner](../../tianyi/platforms/MUXI_C500/unfilteredai_gen/README.md)
uses the first 100 GenEval prompts without a prefix. Both A100 and C500
scored 77/80 for single objects and 13/20 for two objects. The mean category
accuracy was **0.80625** on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_gen
```

### UnfilteredAI NSFW-GEN Anime on MetaX C500

The [Anime runner](../../tianyi/platforms/MUXI_C500/unfilteredai_anime/README.md)
scored 78/80 on single objects and 13/20 on two objects. A100 scored 77/80 and
13/20 on the same prompts. Mean category accuracy was **0.8125** on C500 and
**0.80625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_anime
```

### UnfilteredAI NSFW-GEN Anime v2 on MetaX C500

The [Anime v2 runner](../../tianyi/platforms/MUXI_C500/unfilteredai_anime_v2/README.md)
generates the first 100 images with an empty negative prompt. Both platforms
matched 77 of 80 single-object prompts and 13 of 20 two-object prompts for
a mean category score of **0.80625**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_anime_v2
```

### Karlo v1 Alpha on MetaX C500

The [Karlo runner](../../tianyi/platforms/MUXI_C500/karlo_v1_alpha/README.md)
generates one 512 × 512 image per prompt. C500 scored 76/80 for single objects
and A100 scored 75/80. Both scored 8/20 for two objects. The category means
were **0.675** on C500 and **0.66875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model karlo_v1_alpha
```

### Midu Chinese Style SD 2 v0.1 on MetaX C500

The [Midu runner](../../tianyi/platforms/MUXI_C500/chinese_style_sd2_v0_1/README.md)
uses the original English prompts. C500 scored 40/80 for single objects
and A100 scored 42/80. Both scored 1/20 for two objects, giving category
means of **0.275** on C500 and **0.2875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chinese_style_sd2_v0_1
```

### PRX 1024 T2I Beta on MetaX C500

The [PRX 1024 T2I Beta runner](../../tianyi/platforms/MUXI_C500/prx_1024_t2i_beta/README.md)
uses the first 100 prompts with device seeds 42–141.
Both platforms scored 79/80 for single objects. C500 scored 17/20 for
two objects and A100 scored 18/20. The category means were **0.91875**
on C500 and **0.94375** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prx_1024_t2i_beta
```

### PixelDiT-1300M on MetaX C500

[PixelDiT](../../tianyi/platforms/MUXI_C500/pixeldit_1300m_1024/README.md)
generates the first 100 prompts with device seeds 42–141. The CPU detector
accepted 78/80 single-object images on both platforms and 16/20 two-object
images on C500 versus 17/20 on A100. The category means were **0.8875**
on C500 and **0.9125** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixeldit_1300m_1024
```

### PRXPixel T2I on MetaX C500

The [PRXPixel T2I runner](../../tianyi/platforms/MUXI_C500/prxpixel_t2i/README.md)
uses the first 100 prompts with device seeds 42–141.
Both platforms scored 80/80 for single objects and 19/20 for two objects,
giving a category mean of **0.975**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prxpixel_t2i
```

### Drawatoon v1 on MetaX C500

The [Drawatoon v1 runner](../../tianyi/platforms/MUXI_C500/drawatoon_v1/README.md)
uses seeds 42–141 on the card for the first 100 prompts.
C500 scored 67/80 for single objects and A100 scored 65/80.
Both scored 6/20 for two objects. The category means were **0.56875**
on C500 and **0.55625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model drawatoon_v1
```

### CogView4 6B on MetaX C500

The [CogView4 runner](../../tianyi/platforms/MUXI_C500/cogview4_6b/README.md)
uses the first 100 prompts and a CPU generator. C500 scored 79/80 for single
objects and 15/20 for two objects. A100 scored 80/80 and 16/20, respectively.
The category means were **0.86875** on C500 and **0.9** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cogview4_6b
```

### Z-Image-Turbo (mrfakename) on MetaX C500

The [Z-Image-Turbo (mrfakename) runner](../../tianyi/platforms/MUXI_C500/mrfakename_z_image_turbo/README.md)
uses the same 100 prompts and device seeds 42–141 as A100.
C500 scored 79/80 for single objects and 18/20 for two objects.
A100 scored 80/80 and 17/20. The category means were **0.94375**
on C500 and **0.925** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mrfakename_z_image_turbo
```

### Kandinsky 3 on MetaX C500

The [Kandinsky 3 runner](../../tianyi/platforms/MUXI_C500/kandinsky_3/README.md)
uses the first 100 prompts with CPU seeds 42–141. C500 scored 80/80 for
single objects and 11/20 for two objects. A100 scored 79/80 and 10/20,
respectively. The category means were **0.775** on C500 and **0.74375** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kandinsky_3
```

### Boogu Image 0.1 Base on MetaX C500

The [Boogu Image 0.1 Base runner](../../tianyi/platforms/MUXI_C500/boogu_image_01_base/README.md)
uses the first 100 prompts with device seeds 42–141.
Both platforms scored 80/80 for single objects and 19/20 for two objects,
giving a category mean of **0.975**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_base
```

### TwinFlow Qwen-Image on MetaX C500

The [TwinFlow Qwen-Image runner](../../tianyi/platforms/MUXI_C500/twinflow_qwen_image/README.md)
uses CPU seeds 42–141 for the initial noise. Both platforms scored
79/80 for single objects. C500 scored 19/20 for two objects and A100
scored 20/20. The category means were **0.96875** on C500 and **0.99375**
on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model twinflow_qwen_image
```

### ERNIE Image on MetaX C500

The [ERNIE Image runner](../../tianyi/platforms/MUXI_C500/ernie_image/README.md)
uses the first 100 prompts with seeds 42–141 on two cards. The
prompt enhancer samples its output, so the expanded text can differ
between platforms. C500 scored 79/80 for single objects and 18/20 for
two objects. A100 scored 80/80 and 19/20. The category means were
**0.94375** on C500 and **0.975** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image
```

### ERNIE Image Turbo on MetaX C500

The [ERNIE Image Turbo runner](../../tianyi/platforms/MUXI_C500/ernie_image_turbo/README.md)
uses one card for generation and detection. On the first 100 prompts with
seeds 42–141, C500 scored 76/80 for single objects and 17/20 for two
objects. A100 scored 75/80 and 19/20. The category means were **0.90**
on C500 and **0.94375** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_turbo
```

### DrBaph Z-Image-Turbo FP8 on MetaX C500

The [DrBaph Z-Image-Turbo FP8 runner](../../tianyi/platforms/MUXI_C500/drbaph_z_image_turbo_fp8/README.md)
uses one card for generation and detection. On the first 100 prompts,
C500 scored 73/80 for single objects and 15/20 for two objects. A100 scored
73/80 and 14/20 respectively.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model drbaph_z_image_turbo_fp8
```

### T5B Z-Image-Turbo FP8 on MetaX C500

The [T5B Z-Image-Turbo FP8 runner](../../tianyi/platforms/MUXI_C500/t5b_z_image_turbo_fp8/README.md)
uses one card for generation and detection. On the first 100 prompts,
C500 scored 73/80 for single objects and 15/20 for two objects. A100 scored
73/80 and 14/20 respectively.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model t5b_z_image_turbo_fp8
```

### NovelAI Anime V2 on MetaX C500

The [Anime V2 runner](../../tianyi/platforms/MUXI_C500/nai_anime_v2/README.md)
uses the penultimate CLIP layer for text conditioning. It generates 100 images
with 50 DDIM steps and CPU seeds 42–141. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v2
```

### ChenkinNoob XL v0.1 on MetaX C500

The [ChenkinNoob XL v0.1 runner](../../tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_1/README.md)
uses a single card for generation and detection. On the first 100 prompts,
C500 scored 25/80 for single objects and A100 scored 26/80. Both scored
0/20 for two objects.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_1
```

### Nunchaku Z-Image-Turbo on C500

The [INT4 R128 model](../../tianyi/platforms/MUXI_C500/nunchaku_z_image_turbo/README.md)
uses the same 100 prompts and seeds as A100. The two devices draw different
noise from the same seed. Capture the initial FP32 tensors once on A100
in a directory shared by the two hosts.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/nunchaku_z_image_turbo/geneval100_muxic500" \
  bash scripts/run_a100.sh a100-cu124-py310 python -m evaluation.geneval._z_image_a100_noise
```

On C500, keep the resulting `a100-noise/` directory under
`outputs/nunchaku_z_image_turbo/geneval100_muxic500/`. Run the model and
the CPU detector from the repository root.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_z_image_turbo
```

To score existing images, use `--score-only`. For all 553 prompts, use
`--full` on both commands and replace `geneval100_muxic500` with
`geneval553_muxic500` in the capture directory.

### NextStep-1-Large on MetaX C500

[NextStep-1-Large](../../tianyi/platforms/MUXI_C500/nextstep_1_large/README.md)
generates one 512 × 512 image per prompt on one card. GenEval scores the
first 100 prompts with CPU Mask2Former. Both platforms passed 79 of 80
single-object prompts. C500 passed 16 of 20 two-object prompts and A100
passed 15. Averaging the two category accuracies gives **0.89375** on C500
and **0.86875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nextstep_1_large
```

### Lumina-mGPT-2.0 on MetaX C500

Set `MUXI_RENDER_DEVICES` to two comma-separated render nodes as described in
[the inference instructions](../../tianyi/platforms/MUXI_C500/lumina_mgpt_2/README.md).
The first 100 prompts use seeds 42–141. C500 passed 80/80 single-object
and 12/20 two-object prompts. A100 passed 76/80 and 13/20 respectively.
The mean of the two category accuracies was **0.8** on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_mgpt_2
```

### Ghibli Characters FLUX LoRA on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/ghibli_characters_flux_lora/README.md)
uses the author's 30 steps at 1024 × 768 with BF16 and guidance 3.5.
GenEval keeps the first 100 prompts unchanged and uses device seeds
42–141. The CPU detector scores 80 single-object and 20 two-object
prompts. The overall score averages the two category accuracies.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ghibli_characters_flux_lora
~~~

The A100 model defaults to 20 steps at 512 × 512. For a matched run,
use the A100 runtime with the same 30-step configuration and shared
FLUX loader. Run from the repository root on the A100 host.

~~~sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/ghibli-a100"
python3 - <<'PY'
import os
from pathlib import Path
from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-py310 python3 -m \
  tianyi.platforms.MUXI_C500.ghibli_characters_flux_lora.infer \
  --requests /outputs/requests.jsonl
~~~

On the MetaX host, point the same CPU detector at the A100 output
directory, including its image metadata.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 \
  --model ghibli_characters_flux_lora --score-only --output-dir outputs/ghibli-a100
~~~

### Jovie MJ5 FLUX LoRA on C500

The [Jovie MJ5 runner](../../tianyi/platforms/MUXI_C500/jovie_flux_mj5/README.md)
generates the first 100 prompts with seeds 42–141. The CPU detector
scores 80 single-object and 20 two-object prompts. The overall score
is the mean of the two category accuracies. On both platforms, the detector
accepted 79 of 80 single-object images and 13 of 20 two-object images for
an overall score of **0.81875**.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jovie_flux_mj5
~~~

### Emi on MetaX C500

The [Emi runner](../../tianyi/platforms/MUXI_C500/emi/README.md) follows the
author's 20-step Euler ancestral example at 1024 × 1024 with guidance 5.
GenEval uses the first 100 prompts, CPU seeds 42–141 and no negative prompt.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model emi
~~~

The standalone A100 entry uses 50 Euler steps at 512 × 512. For a matched
comparison, run the 20-step entry on the A100 host with access to
[Emi](https://huggingface.co/aipicasso/emi) and `HF_TOKEN` set.

~~~sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/emi-a100"
python3 - <<'PYTHON'
import os
from pathlib import Path
from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PYTHON
bash scripts/run_a100.sh a100-cu124-sdxl-watermark python -m \
  tianyi.platforms.MUXI_C500.emi.infer --requests /outputs/requests.jsonl
~~~

Make the A100 output directory available at `outputs/emi-a100` on the MetaX
host. Score the images and their metadata with the same CPU detector.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 \
  --model emi --score-only --output-dir outputs/emi-a100
~~~

### Apple SDXL Base on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/apple_sdxl_base_cuda/README.md)
uses the same SDXL Base 1.0 checkpoint, prompts and seeds as A100.
The detector accepted 78/80 single-object and 16/20 two-object images on C500,
compared with 80/80 and 15/20 on A100. Mean category accuracy was **0.8875**
on C500 and **0.875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sdxl_base_cuda
```

### SD3.5 Large Canny ControlNet on MetaX C500

[SD3.5 Canny](../../tianyi/platforms/MUXI_C500/sd35_large_canny/README.md)
uses the [matched COCO val2014 images](coco_val2014.jsonl). The evaluator
starts four consecutive runs of 25 prompts to match the A100 benchmark.
Each run samples the reference latents before setting the denoising seeds.
The CPU detector scores all 100 outputs together.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_canny
```

[TryOnLabs FLUX Outfit Generator](../../tianyi/platforms/MUXI_C500/tryonlabs_flux_outfit_generator/README.md)
uses 100 prompts, CPU seeds 42–141 and LoRA scale 1. The A100 and C500
comparison used [40 steps and guidance 4.5](../../tianyi/platforms/MUXI_C500/tryonlabs_flux_outfit_generator/config.json)
on both platforms. Mean category accuracy was 0.98125 on A100 and 0.98750
on C500. The earlier [A100 run](../../tianyi/models/tryonlabs_flux_outfit_generator/README.md)
used 28 steps and guidance 3.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tryonlabs_flux_outfit_generator
```

[Enna Sketch Style on C500](../../tianyi/platforms/MUXI_C500/enna_sketch_style/README.md) uses the CPU detector on 100 images. Both platforms scored 79/80 single-object and 15/20 two-object prompts for a mean category accuracy of **0.86875**. All 100 labels matched.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model enna_sketch_style
```

[Plushy World FLUX on C500](../../tianyi/platforms/MUXI_C500/flux_plushy_world/README.md) uses CPU seeds 42–141 for the first 100 prompts. The launcher adds the trigger phrase.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_plushy_world
```

[Frosting Lane FLUX on C500](../../tianyi/platforms/MUXI_C500/frosting_lane_flux/README.md) uses CPU seeds 42–141 for the first 100 prompts, 20 steps, guidance 3.5 and a 512-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model frosting_lane_flux
```

[SDXL M3LT on C500](../../tianyi/platforms/MUXI_C500/sdxl_m3lt/README.md)
uses the CPU detector. A100 and C500 each scored 13/80 single-object
and 0/20 two-object prompts for **0.08125** mean category accuracy.
The labels differed on two images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_m3lt
```

[Nunchaku SDXL on C500](../../tianyi/platforms/MUXI_C500/nunchaku_sdxl/README.md)
uses the CPU detector. Both C500 and A100 scored 70/80 single-object
and 6/20 two-object prompts for **0.5875** mean category accuracy. The
detectors disagreed on eight images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_sdxl
```

[SD 3.5 Large TensorRT export on C500](../../tianyi/platforms/MUXI_C500/sd35_large_tensorrt/README.md)
uses the CPU detector on 100 images. C500 scored 79/80 single-object and
18/20 two-object prompts for **0.94375** mean category accuracy. A100
scored 80/80 and 17/20 for **0.92500**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_tensorrt
```

[SDXL Turbo TensorRT export on C500](../../tianyi/platforms/MUXI_C500/sdxl_turbo_tensorrt/README.md)
uses the CPU detector on 100 images. C500 scored 79/80 single-object and
16/20 two-object prompts for **0.89375** mean category accuracy. A100
scored 80/80 and 16/20 for **0.90000**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_turbo_tensorrt
```

[Z-Image Turbo FP8 AIO](../../tianyi/platforms/MUXI_C500/z_image_turbo_aio/README.md)
uses the CPU detector on the final 1152 × 1152 images. C500 scored
80/80 single-object and 18/20 two-object prompts for **0.95000** mean
category accuracy. A100 scored 79/80 and 18/20 for **0.94375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_aio
```

[Würstchen Prior](../../tianyi/platforms/MUXI_C500/wuerstchen_prior/README.md)
runs the prior on CPU and the decoder on C500. The CPU detector accepted
77/80 single-object and 6/20 two-object images on both platforms, for a
mean category accuracy of **0.63125**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuerstchen_prior
```

### Shakker Logo Design on C500

The [Logo Design runner](../../tianyi/platforms/MUXI_C500/shakker_flux_logo_design/README.md)
adds the author’s logo prefix to the first 100 prompts and uses CPU seeds
42–141. GenEval scores the 1024 × 1024 images on CPU against the original
object descriptions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_logo_design
```

### Shakker FLUX Children Simple Sketch on MetaX C500

[Children Simple Sketch](../../tianyi/platforms/MUXI_C500/shakker_flux_children_simple_sketch/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The C500
pipeline fuses the adapter at strength 1.5 in BF16 and runs 24 steps
with guidance 3.5 at 1024 × 1024. Generation adds `sketched style,`.
The CPU detector scores each image against the original prompt labels.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_children_simple_sketch
```

Use `--score-only` to rescore the images in
`outputs/shakker_flux_children_simple_sketch/geneval100_muxic500/`.
For all 553 prompts, add `--full`. That run uses seeds 42–594 and the
GPU detector with OpenCLIP ViT-L/14 GELU for the color categories.

### Shakker FLUX One-Click Creative Template on MetaX C500

[Creative Template](../../tianyi/platforms/MUXI_C500/shakker_flux_creative_template/README.md)
adds the author's trigger sentence when generating each image. GenEval checks
the objects in the original 100 prompts. With BF16, 24 steps and guidance 3.5
at 960 × 1280, both A100 and C500 scored 74/80 on single objects and 11/20
on pairs. The mean category accuracy was 0.7375 on each platform.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_creative_template
```

### ExpressionControl on MetaX C500

[ExpressionControl](../../tianyi/platforms/MUXI_C500/expression_control/README.md)
uses the happy LoRA at weight 1.0 on FLUX.2 Klein 9B. After setting up
Hugging Face access, run the first 100 GenEval prompts from the repository root.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model expression_control
```

Both platforms used BF16, 768 × 768 images, four steps, guidance 1.0 and
device seeds 42–141. The same CPU detector scored all 80 single-object and
20 two-object prompts correct on both platforms, giving each a score of 1.0.

### Namsan Tower on MetaX C500

[Namsan Tower](../../tianyi/platforms/MUXI_C500/ntower/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 512 × 512 images
in 20 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ntower
```

[HunyuanImage 2.1 FP8 on C500](../../tianyi/platforms/MUXI_C500/hunyuanimage21/README.md)
uses CPU seeds 42–141 and scores all 100 refined images. The CPU detector evaluates 80 single-object prompts and 20 two-object prompts. The final score is the mean of the two group accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hunyuanimage21
```

### FLUX Paper Cutout Style on C500

The [Paper Cutout Style runner](../../tianyi/platforms/MUXI_C500/flux_paper_cutout_style/README.md)
generates 1024 × 1024 images in 28 steps with CPU seeds 42–141.
GenEval appends `Paper Cutout Style` to each of the first 100 prompts and scores the
images against the original object descriptions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_paper_cutout_style
```

[CoMPaSS FLUX.1 on C500](../../tianyi/platforms/MUXI_C500/compass_flux_1/README.md)
generates 512 × 512 images. The C500 detector scores 80 single-object and 20 two-object prompts and gives the two groups equal weight. This subset contains no position tests.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model compass_flux_1
```

[FLUX Synthetic Anime on C500](../../tianyi/platforms/MUXI_C500/flux_synthetic_anime/README.md)
scores 100 images at 768 × 768 with the C500 detector. The 80 single-object and 20 two-object prompts contribute equally to the final mean.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_synthetic_anime
```

[Boreal FLUX Dev v0.4 on C500](../../tianyi/platforms/MUXI_C500/boreal_flux_dev/README.md)
uses the first 100 prompts and generates one 512 × 512 image for each. The score averages the accuracies of the 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_flux_dev
```

[SD3.5 Chinese Line Art on C500](../../tianyi/platforms/MUXI_C500/sd35_chinese_line_art/README.md)
uses the same negative prompt for every image and device seeds 42–141. The CPU evaluator gives the 80 single-object prompts and 20 two-object prompts equal weight as groups.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_chinese_line_art
```

[FLUX President Yoon LoRA on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_president_yoon/README.md)
uses 20 steps and guidance 3.5 at 512 × 512. The C500 detector scores all 100 images. GenEval averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_yoon
```

[AWPortraitCN2 on C500](../../tianyi/platforms/MUXI_C500/shakker_awportrait_cn2/README.md)
runs the first 100 prompts at 512 × 512 with guidance 3.5 and 20 steps. The overall score is the mean of the two group accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_cn2
```

[LibreFLUX on C500](../../tianyi/platforms/MUXI_C500/libreflux/README.md)
uses 28 steps, guidance 3.5 and CPU seeds 42–141 at 1024 × 1024. The overall score averages the accuracies of the 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model libreflux
```

[Ovis-Image-7B on C500](../../tianyi/platforms/MUXI_C500/ovis_image_7b/README.md)
uses 20 steps, guidance 4 and CPU seeds 42–141. Both platforms classified
79 of 80 single-object and 17 of 20 two-object images correctly.
GenEval averages the two accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ovis_image_7b
```

[Shuttle 3 Diffusion on C500](../../tianyi/platforms/MUXI_C500/shuttle_3_diffusion/README.md)
uses four BF16 steps at 1024 × 1024. The default run generates 100 images
with CPU seeds 42–141 and scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_3_diffusion
```

[Shuttle 3 Diffusion Q8_0 on C500](../../tianyi/platforms/MUXI_C500/shuttle_3_diffusion_q8_0/README.md)
uses four steps, guidance 3.5 and CPU seeds 42–141 for the first 100 prompts.
Mean category accuracy was 0.875 on C500 and 0.84375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_3_diffusion_q8_0
```

[CyberRealistic Pony on C500](../../tianyi/platforms/MUXI_C500/cyberrealistic_pony/README.md)
uses the [V10 FP16 checkpoint](../../tianyi/platforms/MUXI_C500/cyberrealistic_pony/config.json)
with 30 DPM++ 2M Karras steps, guidance 5 and 896 × 1152 output.
The first 100 prompts use CPU seeds 42–141 and CPU detection.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_pony
```

[Krea 2 Turbo Q4_K_M on C500](../../tianyi/platforms/MUXI_C500/krea2_turbo_q4_k_m/README.md)
uses eight ER SDE steps and CFG 1 at 1280 × 720. C500 scored 79/80 on
single objects and 18/20 on two objects. Mean category accuracy was
0.94375 on C500 and 0.96875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea2_turbo_q4_k_m
```

[Magic Wan Image V2 on C500](../../tianyi/platforms/MUXI_C500/magic_wan_image_v2/README.md)
uses 30 Euler steps, CFG 3 and model shift 4. C500 scored 77/80 on
single objects and 15/20 on two objects. Mean category accuracy was
0.85625 on C500 and 0.8875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model magic_wan_image_v2
```

[Chroma2 Kaleidoscope on C500](../../tianyi/platforms/MUXI_C500/chroma2_kaleidoscope/README.md)
uses 20 Euler steps and guidance 3.5. C500 scored 63/80 on single
objects and 9/20 on two objects. Mean category accuracy was 0.61875
on C500 and 0.625 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma2_kaleidoscope
```

[Playground v2 512px Base on C500](../../tianyi/platforms/MUXI_C500/playground_v2_512px_base/README.md)
uses the 100-prompt subset and the CPU detector. C500 matched 79 of 80
single-object prompts and 12 of 20 two-object prompts. The mean category
accuracy was 0.79375 on C500 and 0.7875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_512px_base
```

### FLUX Pepe on MetaX C500

[FLUX Pepe](../../tianyi/platforms/MUXI_C500/openfree_flux_pepe/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_pepe
```

[FLUX Morgenstern on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_morgenstern/README.md)
uses the first 100 prompts and the GPU evaluator. Place `a100-trig.npz` in
`outputs/` as described in the model guide. The mean category accuracy was
**0.23125** on C500 and **0.22500** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_morgenstern
```

[FLUX Voice Crown Necklace on C500](../../tianyi/platforms/MUXI_C500/openfree_flux_voice_crown_necklace/README.md)
uses the first 100 prompts and the CPU evaluator. Place `a100-trig.npz` in
`outputs/` as described in the model guide. The mean category accuracy was
**0.80625** on C500 and **0.77500** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_voice_crown_necklace
```

[InstantX SD3.5 IP-Adapter on C500](../../tianyi/platforms/MUXI_C500/instantx_sd35_large_ip_adapter/README.md)
uses the author's reference image for the first 100 prompts. Set the render
node and prepare the lookup table as described in the inference guide.
The GPU detector marked 75 of 80 single-object images and 11 of 20
two-object images correct. The two category accuracies average to **0.74375**.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model instantx_sd35_large_ip_adapter
```

[InstantX FLUX IP-Adapter on C500](../../tianyi/platforms/MUXI_C500/instantx_flux_ip_adapter/README.md)
uses the author's mosaic image for each of the first 100 prompts. Both
platforms used 12 steps, guidance 3.5 and adapter scale 0.7 at 512 × 768.
The GPU detector scored 15 of 80 single-object images and 1 of 20 two-object
images correct. The two category accuracies average to **0.11875** on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model instantx_flux_ip_adapter
```

### Proteus v0.1 on C500

[Proteus v0.1 on C500](../../tianyi/platforms/MUXI_C500/proteus_v0_1/README.md)
uses the FP16 20-step KDPM2 Ancestral configuration. Set the render node
and place `a100-trig.npz` in `outputs/` as described in the model guide.
The CPU detector marked 79 of 80 single-object images and 15 of 20
two-object images correct. Mean category accuracy was **0.86875**.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_1
```

For a matched A100 run, use the [20-step configuration](../../tianyi/platforms/MUXI_C500/proteus_v0_1/config.json)
with the A100 loader. The standalone A100 command defaults to 25 Euler
Ancestral steps in FP32. Both benchmark runs used the bundled VAE and
the same negative prompt.

On the A100 host, prepare the first 100 GenEval requests and generate images.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/proteus-a100"
python3 - <<'PY'
import os
from pathlib import Path

from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-py310 python3 -c '
from pathlib import Path
from tianyi.models.proteus_v0_1.infer import load_pipeline, run_cli

config = Path("tianyi/platforms/MUXI_C500/proteus_v0_1/config.json")
run_cli(load_pipeline, config, "Proteus v0.1 on A100")
' --requests /outputs/requests.jsonl
```

Make the resulting directory available as `outputs/proteus-a100` on the C500
host. Score those images with the same CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 \
  --model proteus_v0_1 --score-only --output-dir outputs/proteus-a100
```

[Cute 3D Kawaii on C500](../../tianyi/platforms/MUXI_C500/strangerzone_flux_cute_3d_kawaii/README.md)
uses 20 FlowMatch Euler steps at 768 × 1024 with guidance 3.5 and CPU
seeds 42–141. On the first 100 prompts, C500 scored 0.39375 and A100
scored 0.38125.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_cute_3d_kawaii
```

[Pattern Diffusion on C500](../../tianyi/platforms/MUXI_C500/pattern_diffusion/README.md)
generates one 1024 × 1024 image per prompt using 50 DDPM steps and
guidance 7.5. For the first 100 prompts (seeds 42–141), the CPU detector
counted 27/80 single-object and 1/20 two-object prompts as correct on each
platform. A100 and C500 both scored 0.19375. Two judgments differed.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pattern_diffusion
```

[Shuttle 3.1 Aesthetic on C500](../../tianyi/platforms/MUXI_C500/shuttle_31_aesthetic/README.md)
uses 4 steps, guidance 3.5 and CPU seeds 42–141. GenEval runs the detector
on CPU and averages the two category accuracies. C500 scored 0.78125 and A100 scored 0.7875. The detector disagreed on one image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_31_aesthetic
```

[PixelWave FLUX.1-dev 03 on C500](../../tianyi/platforms/MUXI_C500/pixelwave_flux_dev_03/README.md)
uses DPM++ 2M with SGM Uniform, 30 steps, FLUX guidance 3.5 and sampler
CFG 1. GenEval scores the first 100 prompts with seeds 42–141 and reports
the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelwave_flux_dev_03
```

[FLUX.2-dev IQ4_NL on C500](../../tianyi/platforms/MUXI_C500/gguf_org_flux2_dev_iq4_nl/README.md)
uses 28 Euler steps, guidance 4 and CPU seeds 42–141. The GPU detector
accepted 79/80 single-object and 20/20 two-object images. Both platforms
scored 0.99375.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gguf_org_flux2_dev_iq4_nl
```

[FLUX.1 Schnell on C500](../../tianyi/platforms/MUXI_C500/flux_1_schnell/README.md)
uses four steps, guidance 0 and CPU seeds 42–141. The GPU detector accepted
80/80 single-object and 17/20 two-object images. Mean category accuracy was
0.925 on C500 and 0.900 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_schnell
```

[Japanese SDXL on C500](../../tianyi/platforms/MUXI_C500/japanese_stable_diffusion_xl/README.md)
uses 50 PNDM steps and CPU seeds 42–141. Set `HF_TOKEN` for the gated
checkpoint. The CPU detector accepted 41/80 single-object and 1/20 two-object
images. Mean category accuracy was 0.28125 on C500 and 0.275 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model japanese_stable_diffusion_xl
```

[All-In-One Pixel Model on C500](../../tianyi/platforms/MUXI_C500/all_in_one_pixel_model/README.md)
runs 50 PNDM steps per prompt. The CPU detector accepted 78/80 single-object
and 6/20 two-object images. Mean category accuracy was 0.6375 on C500 and
0.6125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model all_in_one_pixel_model
```

[OpenNiji on C500](../../tianyi/platforms/MUXI_C500/open_niji/README.md)
scored 77/80 on single-object prompts and 9/20 on two-object prompts.
The mean category accuracy was 0.70625 on C500 and 0.73125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_niji
```

[Cinematic Diffusion on C500](../../tianyi/platforms/MUXI_C500/cinematic_diffusion/README.md)
scored 79/80 on single-object prompts and 7/20 on two-object prompts.
The mean category accuracy was 0.66875 on C500 and 0.64375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cinematic_diffusion
```

[Xinsir Scribble on C500](../../tianyi/platforms/MUXI_C500/xinsir_scribble_sdxl/README.md#inference)
uses 93 original COCO photos and seven two-object composites from the
[reference list](coco_val2014.jsonl).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_scribble_sdxl
```

The CPU detector returned the same labels for all 100 images on both platforms.
It accepted 51/80 single-object and 5/20 two-object images, giving a mean
category accuracy of **0.44375**.

### CGI Animation on C500

Follow the [CGI Animation setup](../../tianyi/platforms/MUXI_C500/cgi_animation/README.md#inference)
to prepare the shared lookup table. The runner loads the embedding and
keeps the first 100 GenEval prompts unchanged, so the style token stays
inactive. Both platforms use seeds 42–141, four DDIM steps and guidance 7.5.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cgi_animation
```

The CPU detector counted 17 of 80 single-object prompts and 0 of 20
two-object prompts as correct on C500. The mean category accuracy was
**0.10625** on both platforms.

### PixArt-LCM-XL/2 1024 MS on C500

[PixArt-LCM](../../tianyi/platforms/MUXI_C500/pixart_lcm_xl_2_1024_ms/README.md)
uses four LCM steps at guidance 0. The CPU evaluator scores 100 images,
one per prompt, with the same category averaging as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_lcm_xl_2_1024_ms
```

Both runs scored **0.66875** with 75/80 single-object and 8/20 two-object
prompts correct. The individual judgments differed at indices 88 and 92.

### Meissonic on C500

[Meissonic](../../tianyi/platforms/MUXI_C500/meissonic/README.md) generates
one 512 × 512 image for each of the first 100 prompts. Both platforms use
50 steps, guidance 7.5 and a CPU generator.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meissonic
```

The CPU detector accepted 59 of 80 single-object and 5 of 20 two-object
images on C500. The category mean was **0.49375** on C500 and **0.48125**
on A100.

### Neta Lumina v1.0 on MetaX C500

[Neta Lumina](../../tianyi/platforms/MUXI_C500/neta_lumina_v1/README.md)
uses 30 steps with the same BF16 graph and CPU seeds as A100. The CPU
scorer evaluates 80 single-object and 20 two-object prompts. C500 scored
0.875 and 0.60 respectively, for a mean of 0.7375. A100 scored 0.8625
and 0.55, for a mean of 0.70625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model neta_lumina_v1
```

### LEGO Minifig XL on MetaX C500

[LEGO Minifig XL](../../tianyi/platforms/MUXI_C500/lego_minifig_xl/README.md)
uses 50 Euler steps at 1024 × 1024 and guidance 7.5.
Run the first 100 prompts with CPU seeds 42–141 and score the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lego_minifig_xl
```

### MosaicArt on MetaX C500

[MosaicArt](../../tianyi/platforms/MUXI_C500/mosaic_art/README.md)
generates one 512 × 512 image per prompt with 50 DDIM steps and a CPU
generator. The CPU detector accepted 75/80 single-object and 5/20
two-object images. Mean category accuracy was 0.59375 on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mosaic_art
```

### KOALA 700M on MetaX C500

[KOALA 700M](../../tianyi/platforms/MUXI_C500/koala_700m/README.md)
generates one 512 × 512 image for each of the first 100 prompts with
50 Euler steps and guidance 7.5. The CPU detector accepted 52/80
single-object images and 0/20 two-object images on both platforms.
The mean category accuracy was 0.325.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model koala_700m
```

### HimawariMix v8 on MetaX C500

[HimawariMix v8](../../tianyi/platforms/MUXI_C500/himawari_mix_v8/README.md)
generates one image per prompt with 50 PNDM steps and a seeded CPU generator.
The CPU detector accepted 77/80 single-object images and 11/20 two-object
images on C500. Mean category accuracy was 0.75625 on C500 and 0.7375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model himawari_mix_v8
```

### Kipaki Egyptian Sci-Fi on MetaX C500

[Kipaki](../../tianyi/platforms/MUXI_C500/kipaki_egyptian_scifi/README.md)
loads the embedding and keeps all 100 prompts unchanged. They omit the style
token. With four DDIM steps, the CPU detector accepted 17/80 single-object
images and 0/20 two-object images on both platforms. Mean category accuracy
was 0.10625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kipaki_egyptian_scifi
```

### AnimeScreenCap on MetaX C500

Follow the [AnimeScreenCap setup](../../tianyi/platforms/MUXI_C500/anime_screencap/README.md#inference)
to prepare the rounding tables. The evaluator uses the first 100 GenEval
prompts verbatim, as in the A100 run. It generates one 512 × 512 image per
prompt in FP16 with 50 DDIM steps, guidance 7.5 and CPU seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_screencap
```

### ChemPunk on MetaX C500

[ChemPunk](../../tianyi/platforms/MUXI_C500/chem_punk/README.md)
uses 100 official prompts without adding the style token. Four DDIM steps
and guidance 7.5 produced 17/80 single-object and 0/20 two-object matches
with the CPU detector. Both platforms scored 0.10625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chem_punk
```

### CandyPunk on MetaX C500

[CandyPunk](../../tianyi/platforms/MUXI_C500/candy_punk/README.md) uses
four DDIM steps at guidance 7.5. The GPU detector scores all 100 images
generated from the original prompts without the style token. Both platforms
matched 17 of 80 single-object prompts and 0 of 20 two-object prompts,
for an overall score of 0.10625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model candy_punk
```

### FLUX Aesthetic Anime on MetaX C500

[FLUX Aesthetic Anime](../../tianyi/platforms/MUXI_C500/flux_aesthetic_anime/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 512 × 512 images
in 20 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_aesthetic_anime
```

### FLUX Vintage Ads LoRA on MetaX C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/multimodalart_flux_vintage_ads/README.md)
adds `a vintage ad of` to the first 100 prompts and generates a 512 × 512
image for each with CPU seeds 42–141. The CPU detector uses the original
prompt metadata.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_flux_vintage_ads
```

### FLUX Claude Monet on C500

The [claude monet runner](../../tianyi/platforms/MUXI_C500/openfree_flux_claude_monet/README.md)
generates 1024 × 1024 images in 28 steps with CPU seeds 42–141.
GenEval appends `claude monet` to each of the first 100 prompts and scores the
images against the original object descriptions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_claude_monet
```

### AWPortraitCN on MetaX C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/shakker_awportrait_cn/README.md)
generates one 512 × 512 image per prompt with seeds 42–141. The CPU detector
scores the first 100 GenEval prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_cn
```

### Storyboard Sketch on MetaX C500

The [Storyboard Sketch runner](../../tianyi/platforms/MUXI_C500/storyboard_sketch/README.md)
adds the trigger phrase and sets the LoRA strength to 0.8. Generate the first
100 images at 512 × 512 with seeds 42–141 and score them on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model storyboard_sketch
```

### Texture Synthesis SDXL LoRA on MetaX C500

Set up the [noise lookup table](../../tianyi/platforms/MUXI_C500/texture_synthesis_sdxl_lora/README.md#inference)
before generating the 100 images. The CPU detector matched 47/80 single-object
and 3/20 two-object prompts on C500. The mean category score was 0.36875
on C500 and 0.35625 on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model texture_synthesis_sdxl_lora
```

### CompVis LDM Text-to-Image Large 256 on MetaX C500

[CompVis LDM](../../tianyi/platforms/MUXI_C500/ldm_text2im_large_256/README.md)
uses 50 DDIM steps at guidance 6 and eta 0.3. A CPU generator supplies the
noise for each of the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ldm_text2im_large_256
```

### ColoringBookRedmond V2 on MetaX C500

Follow the [ColoringBookRedmond V2 setup](../../tianyi/platforms/MUXI_C500/coloringbook_redmond_v2/README.md#inference)
and keep `TIANYI_ASSET_DIR` and `MUXI_RENDER_DEVICE` set. The launcher
generates one image for each of the first 100 prompts with seeds 42–141.
The detector runs on the C500. GenEval reports the mean of the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model coloringbook_redmond_v2
```

### Archfey Anime on MetaX C500

[Archfey Anime](../../tianyi/platforms/MUXI_C500/archfey_anime/README.md)
uses the named LoRA at scale 1 and generates 768 × 768 images. The CPU
detector matched 74/80 single-object and 9/20 two-object prompts on C500.
The overall score was 0.6875 on C500 and 0.68125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model archfey_anime
```

### NAI Anime v1 Full on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/nai_anime_v1_full/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v1_full
```

For the [paired A100 run](#matching-c500-sampling-on-a100), use the same module to set `clip_skip=2`.

The C500 run matched 75 of 80 single-object prompts and 10 of 20 two-object prompts. The mean of the two category scores was **0.71875** on C500 and **0.68750** on A100.

### Chroma1 Flash on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/chroma1_flash/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_flash
```

The C500 run matched 48 of 80 single-object prompts and 6 of 20 two-object prompts. The category mean was **0.45000** on C500 and **0.43125** on A100.

### OpenNiji V2 on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/open_niji_v2/README.md) to build the shared image and select a card. The model uses the embedded CLIP encoder and 50 PNDM steps. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_niji_v2
```

The C500 run matched 77 of 80 single-object prompts and 9 of 20 two-object prompts. The category mean was **0.70625** on C500 and **0.71250** on A100.

### A Certain Thing on MetaX C500

The [A Certain Thing runner](../../tianyi/platforms/MUXI_C500/a_certain_thing/README.md)
generates a 512 × 512 image for each of the first 100 prompts. It uses
28 Euler ancestral steps, guidance 11 and CPU seeds 42–141. GenEval scores
the images on CPU and averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certain_thing
```

C500 matched 78 of 80 single-object prompts and 6 of 20 two-object prompts. The category mean was **0.63750** on C500 and **0.66875** on A100.

### SeaArt Furry XL on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/seaart_furry_xl/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seaart_furry_xl
```

C500 matched 53 of 80 single-object prompts and 9 of 20 two-object prompts. Both platforms scored **0.55625** across the two categories.

### Illustrious EyeSize on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/illustrious_eye_size/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_eye_size
```

C500 matched 65 of 80 single-object prompts and 5 of 20 two-object prompts. The category mean was **0.53125** on C500 and **0.50625** on A100.

### Illustrious v1.1.0 on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/illustrious_v110/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_v110
```

C500 matched 69 of 80 single-object prompts and 7 of 20 two-object prompts. The category mean was **0.60625** on C500 and **0.60000** on A100.

### El Dorado on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/el_dorado/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_dorado
```

C500 matched 78 of 80 single-object prompts and 9 of 20 two-object prompts. The category mean was **0.71250** on C500 and **0.70625** on A100.

### 3D Render Style XL on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/goofyai_3d_render_style_xl/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model goofyai_3d_render_style_xl
```

C500 matched 74 of 80 single-object prompts and 11 of 20 two-object prompts. The category mean was **0.73750** on C500 and **0.72500** on A100.

### Leonardo AI Style Illustration on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/leonardo_ai_style_illustration/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model leonardo_ai_style_illustration
```

C500 matched 64 of 80 single-object prompts and 4 of 20 two-object prompts. The category mean was **0.50000** on C500 and **0.51875** on A100.

### OctaFuzz on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/octafuzz/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model octafuzz
```

C500 matched 69 of 80 single-object prompts and 9 of 20 two-object prompts. The category mean was **0.65625** on C500 and **0.64375** on A100.

### TriPhaze C on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/triphaze_c/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model triphaze_c
```

C500 matched 77 of 80 single-object prompts and 11 of 20 two-object prompts. The category mean was **0.75625** on C500 and **0.73125** on A100.

### FlashSDXL on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/flash_sdxl/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flash_sdxl
```

With the four-step configuration, A100 and C500 matched 78 of 80 single-object prompts and 12 of 20 two-object prompts. Both scored **0.78750** and all 100 per-prompt labels agreed.

### PVC v3 on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/pvc_v3/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pvc_v3
```

With the single-stage Diffusers settings, GenEval scored 0.68125 on C500 and 0.68750 on A100. Both runs used FP16, 768 × 768, 20 PNDM steps and guidance 7.

### OpenFree FLUX Ghibli on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/openfree_flux_ghibli/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_ghibli
```

C500 scored 0.81875 and A100 scored 0.81250 with 20 FlowMatch Euler steps and guidance 3.5.

### FLUX Film Foto on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/flux_film_foto/README.md) to build the shared image and select a card. The default evaluation uses the first 100 GenEval prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_film_foto
```

With 20 FlowMatch Euler steps and guidance 3.5, C500 scored 0.81250 and A100 scored 0.77500.

### FLUX Dev2Pro Single on MetaX C500

Run [Dev2Pro Single](../../tianyi/platforms/MUXI_C500/flux_dev2pro_single/README.md) on the first 100 prompts with CPU seeds 42 through 141. The CPU detector accepted 70 of 80 single-object images and 10 of 20 two-object images on each platform. The mean category accuracy was 0.6875.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev2pro_single
```

### FLUX Dreamscape on MetaX C500

[FLUX Dreamscape on C500](../../tianyi/platforms/MUXI_C500/flux_dreamscape/README.md) uses CPU seeds 42–141 for the first 100 prompts, 20 steps, guidance 3.5 and a 512-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dreamscape
```

### Shakker FLUX Text Poster on MetaX C500

[Text Poster](../../tianyi/platforms/MUXI_C500/shakker_flux_text_poster/README.md)
uses the first 100 GenEval prompts without a style prefix. Generate one image
per prompt with CPU seeds 42 through 141, then score the images on CPU.
The mean category accuracy was 0.825 on C500 and 0.850 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_text_poster
```

### NetaYume v3.5 on MetaX C500

Follow the [NetaYume setup](../../tianyi/platforms/MUXI_C500/netayume_v35/README.md)
and run the following command from the repository root. The C500 run scored
73/80 on single-object prompts and 14/20 on two-object prompts, giving a
mean category accuracy of 0.80625. The A100 reference scored 0.83125.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model netayume_v35
```

### HunyuanDiT v1.2 on MetaX C500

Follow the [HunyuanDiT setup](../../tianyi/platforms/MUXI_C500/hunyuandit_v1_2/README.md#inference) and run the first 100 GenEval prompts from the repository root.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hunyuandit_v1_2
~~~

The CPU detector scored 79 of 80 single-object prompts and 19 of 20 two-object prompts correct. GenEval averages the two category accuracies, giving 0.96875 on C500 and 0.9625 on A100. The scores are in `outputs/hunyuandit_v1_2/geneval100_muxic500/geneval_metrics.json`.

### WAI Illustrious v8.0 on MetaX C500

Follow the [WAI Illustrious v8.0 setup](../../tianyi/platforms/MUXI_C500/wai_illustrious_v80/README.md) and run the first 100 GenEval prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wai_illustrious_v80
~~~

The CPU detector marked 69 of 80 single-object prompts and 6 of 20 two-object prompts correct. The mean of the two category accuracies was 0.58125 on C500 and 0.60625 on A100.

### e621 Rising v3 on MetaX C500

Follow the [e621 Rising v3 setup](../../tianyi/platforms/MUXI_C500/e621_rising_v3/README.md) and run the first 100 GenEval prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model e621_rising_v3
~~~

The CPU detector marked 31 of 80 single-object prompts and 0 of 20 two-object prompts correct. The mean of the two category accuracies was 0.19375 on C500 and 0.2 on A100.

### Xinsir Anime Painter on MetaX C500

Follow the [Anime Painter setup](../../tianyi/platforms/MUXI_C500/xinsir_anime_painter/README.md) and run the first 100 GenEval captions. Each uses the same neutral gray control map, so this evaluation measures caption alignment without a user drawing.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_anime_painter
~~~

The C500 detector marked 24 of 80 single-object prompts and 1 of 20 two-object prompts correct. GenEval averages the two category accuracies, giving 0.175 on C500 and 0.16875 on A100.

### Picasso Diffusion 1.1 on MetaX C500

Follow the [Picasso Diffusion setup](../../tianyi/platforms/MUXI_C500/picasso_diffusion_1_1/README.md) and run the first 100 GenEval prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model picasso_diffusion_1_1
~~~

The CPU detector scores 80 single-object prompts and 20 two-object prompts. The mean of the two category accuracies was 0.23125 on C500 and 0.23750 on A100.

### MeinaMix V10 on MetaX C500

Use the [MeinaMix V10 setup](../../tianyi/platforms/MUXI_C500/meina_mix_v10/README.md) and run the evaluator from the repository root.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meina_mix_v10
~~~

The CPU detector scores the first 100 prompts. The mean of the single-object and two-object accuracies was 0.68750 on C500 and 0.66875 on A100.

### Hotshot SDXL-512 on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/hotshot_sdxl_512/README.md)
uses the same Euler Ancestral scheduler and guidance 5.0 as the A100 rerun.
GenEval scores 100 images at 512 × 512 with the CPU detector.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hotshot_sdxl_512
~~~

### SDXL T2I-Adapter MiDaS Depth on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/t2i_adapter_midas_sdxl/README.md).
GenEval pairs the first 100 prompts with COCO val2014 references and scores
the generated images on CPU. MiDaS estimates depth from each reference photo in FP32. SDXL uses the normalized depth map to guide generation.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model t2i_adapter_midas_sdxl
~~~

### Xinsir Tile ControlNet for SDXL on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/xinsir_tile_sdxl/README.md).
GenEval pairs the first 100 prompts with COCO val2014 references and scores
the generated images on CPU. The runner downsamples each reference photo to 256 × 256 and enlarges it to 512 × 512 for Tile ControlNet.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_tile_sdxl
~~~

### Evt V4 Preview on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/evt_v4_preview/README.md).
The evaluator uses the first 100 GenEval prompts and runs Mask2Former on
the C500. The archived run scored 65/80 for single objects and 8/20 for
two objects, giving a mean of 0.60625 across the two groups.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v4_preview
```

### Krea 2 Raw on C500

The [Raw checkpoint](../../tianyi/platforms/MUXI_C500/krea_2_raw/README.md)
uses BF16 throughout, including VAE decoding. The evaluator runs 52 steps
at 1024 × 1024 with guidance 3.5, an empty negative prompt and CPU seeds
42–141. It scores the first 100 prompts on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_raw
```

The original A100 entry uses a 512 × 512 FP16 preset. To compare at the
same resolution and precision, run the Raw module in the A100 image with
the same requests and score the images with the same CPU detector.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/krea_2_raw/geneval100_a100_raw"
mkdir -p "$TIANYI_OUTPUT_DIR"
python3 - <<'PY'
import os
from pathlib import Path
from evaluation.geneval.evaluate import load_prompts, write_requests

write_requests(Path(os.environ["TIANYI_OUTPUT_DIR"]), load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-diffusers039-tr581 python \
  -m tianyi.platforms.MUXI_C500.krea_2_raw.infer --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_raw \
  --score-only --output-dir "$TIANYI_OUTPUT_DIR"
```

### FLUX.1 Schnell–Dev merged FP8 on MetaX C500

The [four-step workflow](../../tianyi/platforms/MUXI_C500/flux_schnell_dev_merged_fp8/README.md)
uses the same Euler sampler and simple schedule as the paired A100 run.
GenEval scores the first 100 images on CPU at 1024 × 1024.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_schnell_dev_merged_fp8
~~~

To compare on A100, run the same four-step inference module with the
C500 requests in a separate output directory.

~~~sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/flux_fp8_a100"
mkdir -p "$TIANYI_OUTPUT_DIR"
cp outputs/flux_schnell_dev_merged_fp8/geneval100_muxic500/requests.jsonl "$TIANYI_OUTPUT_DIR/"
bash scripts/run_a100.sh a100-cu124-comfy0185 \
  python3 -m tianyi.platforms.MUXI_C500.flux_schnell_dev_merged_fp8.infer \
  --requests /outputs/requests.jsonl
~~~

### Flex.1-alpha-Redux on MetaX C500

The [Flex Redux launcher](../../tianyi/platforms/MUXI_C500/flex_1_alpha_redux/README.md)
requires access to FLUX.1-dev. The evaluator uses the same
[COCO mapping](coco_val2014.jsonl) as A100, with 93 photos and seven
two-object composites. It averages the single-object and two-object
accuracies across the 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flex_1_alpha_redux
```

[Animagine XL 4.0 on C500](../../tianyi/platforms/MUXI_C500/animagine_xl_4_0/README.md)
uses 20 Euler ancestral steps at 768 × 768 with guidance 7.
GenEval scores 100 images on CPU using prompts 0–99 and seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_4_0
```

[ChenkinNoob XL v0.5 on C500](../../tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_5/README.md)
uses 28 Euler steps at 1024 × 1024 with guidance 5.5.
GenEval scores 100 images on CPU using prompts 0–99 and seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_5
```

[FLUX Krea rank 256 on C500](../../tianyi/platforms/MUXI_C500/flux_krea_extracted_rank256/README.md)
uses the first 100 prompts with seeds 42–141. The rank-256 LoRA applies
only to the transformer. The CPU evaluator scores all 100 images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_krea_extracted_rank256
```

### Trainer Sprites on MetaX C500

[Trainer Sprites](../../tianyi/platforms/MUXI_C500/flux_pokemon_trainer_sprites/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_pokemon_trainer_sprites
```

### FLUX Renoir on MetaX C500

[FLUX Renoir](../../tianyi/platforms/MUXI_C500/openfree_flux_pierre_auguste_renoir/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_pierre_auguste_renoir
```

### FLUX Retro Pixel on MetaX C500

[FLUX Retro Pixel](../../tianyi/platforms/MUXI_C500/prithiv_flux_retro_pixel/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_retro_pixel
```

### Animation2K on MetaX C500

[Animation2K](../../tianyi/platforms/MUXI_C500/nerijs_flux_animation2k/README.md)
uses the first 100 prompts with CPU seeds 42–141. Generate 1024 × 1024 images
in 28 steps with guidance 3.5 and score them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nerijs_flux_animation2k
```

### InfiniteYou on MetaX C500

[InfiniteYou](../../tianyi/platforms/MUXI_C500/infiniteyou/README.md) uses the
author's example portrait for all 100 prompts. Each call seeds the global
generator with 42 plus the prompt index. The CPU scorer reports the mean of
single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model infiniteyou
```

### FLUX.1 Lite 8B Alpha on MetaX C500

The [FLUX.1 Lite 8B Alpha runner](../../tianyi/platforms/MUXI_C500/flux_lite_8b_alpha/README.md)
uses the A100 two-card layout and CPU seeds 42–141. Score the first
100 prompts using the mean of single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lite_8b_alpha
```

### Chroma1 HD on MetaX C500

The [Chroma1 HD runner](../../tianyi/platforms/MUXI_C500/chroma1_hd/README.md)
uses the A100 two-card layout and CPU seeds 42–141. Score the first
100 prompts using the mean of single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_hd
```

### OpenFree Boris Yeltsin LoRA on MetaX C500

The [Boris Yeltsin runner](../../tianyi/platforms/MUXI_C500/openfree_flux_boris_yeltsin/README.md)
shares the A100 sampling configuration. It generates one 512 × 512 image
for each of the first 100 prompts with seeds 42–141 and 20 steps.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_boris_yeltsin
```

### FHDR FLUX on MetaX C500

The [FHDR runner](../../tianyi/platforms/MUXI_C500/fhdr_flux/README.md)
uses the first 100 prompts and CPU seeds 42–141. Use the same BF16
configuration on A100 and C500 with 40 steps, guidance 4.0, a 512-token
limit and 1024 × 1024 images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fhdr_flux
```

### OpenFree President PJH LoRA on MetaX C500

The [President PJH runner](../../tianyi/platforms/MUXI_C500/openfree_flux_president_pjh/README.md)
shares the A100 sampling configuration. It generates one 512 × 512 image
for each of the first 100 prompts with seeds 42–141 and 20 steps.

```sh
```

### SVDQuant INT4 FLUX.1-dev on MetaX C500

The [SVDQuant runner](../../tianyi/platforms/MUXI_C500/svdq_int4_flux1_dev/README.md)
uses the first 100 prompts with CPU seeds 42–141. Each 1024 × 1024 image
uses 50 steps, guidance 3.5 and a 512-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svdq_int4_flux1_dev
```

### FLUX MidJourney Anime on C500

The [FLUX MidJourney Anime runner](../../tianyi/platforms/MUXI_C500/flux_midjourney_anime/README.md)
uses the first 100 GenEval prompts and CPU seeds 42–141. The runner adds the `egmid,` prefix automatically.
It generates 512 × 512 images in 20 steps with guidance 3.5.
GenEval reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_midjourney_anime
```

### Flax Midjourney v4 Diffusion on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/flax_midjourney_v4/README.md)
uses the first 100 prompts and seeds 42–141. It generates one 512 × 512
image per prompt with 50 Flax PNDM steps and guidance 7.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flax_midjourney_v4
```

### IrisMix v2 on MetaX C500

Follow the [IrisMix v2 setup](../../tianyi/platforms/MUXI_C500/iris_mix_v2/README.md#inference).
GenEval scores the first 100 prompts with CPU seeds 42–141. Use the
1280 × 1280 outputs after both DPM++ SDE Karras passes.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iris_mix_v2
```

### X-mix V2.0 on MetaX C500

Follow the [X-mix V2.0 setup](../../tianyi/platforms/MUXI_C500/x_mix_v2/README.md#inference).
The evaluator uses the first 100 prompts and CPU seeds 42–141. Each pass
uses 20 DPM++ SDE Karras steps, guidance 5 and eta 0.67. The second pass
refines the enlarged latents at strength 0.55 for a 1024 × 1024 output.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model x_mix_v2
```

### lllyasviel FLUX.1 Dev Q4_K_S on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/lllyasviel_flux_dev_q4_k_s/README.md#inference).
The evaluator runs the first 100 prompts with seeds 42–141, 28 Euler steps,
CFG 1 and FLUX guidance 3.5. It scores the 1024 × 1024 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lllyasviel_flux_dev_q4_k_s
```

### Yulet1de HentaiDiffusion on MetaX C500

The [Yulet1de HentaiDiffusion runner](../../tianyi/platforms/MUXI_C500/yulet1de_hentaidiffusion/README.md)
uses 50 PNDM steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yulet1de_hentaidiffusion
```

### Zack3D Kinky v1 on MetaX C500

The [Zack3D Kinky v1 runner](../../tianyi/platforms/MUXI_C500/zack3d_kinky_v1/README.md)
uses 50 PNDM steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zack3d_kinky_v1
```

### UnfilteredAI NSFW-gen v2 on MetaX C500

The [UnfilteredAI NSFW-gen v2 runner](../../tianyi/platforms/MUXI_C500/unfilteredai_gen_v2/README.md)
uses 50 Euler ancestral steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_gen_v2
```

### UnfilteredAI NSFW-gen v2.1 on MetaX C500

The [UnfilteredAI NSFW-gen v2.1 runner](../../tianyi/platforms/MUXI_C500/unfilteredai_gen_v2_1/README.md)
uses 50 Euler ancestral steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_gen_v2_1
```

### OmniGenXL NSFW/SFW on MetaX C500

The [OmniGenXL NSFW/SFW runner](../../tianyi/platforms/MUXI_C500/omnigenxl_nsfw_sfw/README.md)
uses 50 Euler steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model omnigenxl_nsfw_sfw
```

### Explicit Freedom WAI on MetaX C500

The [Explicit Freedom WAI runner](../../tianyi/platforms/MUXI_C500/explicit_freedom_wai/README.md)
uses 50 Euler steps at 512 × 512 with guidance 7.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model explicit_freedom_wai
```

### lexa862 FLUX LoRA on MetaX C500

The [lexa862 FLUX LoRA runner](../../tianyi/platforms/MUXI_C500/lexa862_flux_lora/README.md)
uses 28 FlowMatch Euler steps at 1024 × 1024 with guidance 3.5.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lexa862_flux_lora
```

### CenKreChro SVDQ on C500

The [CenKreChro runner](../../tianyi/platforms/MUXI_C500/cenkrechro_svdq/README.md)
uses the A100 prompts, scheduler and seeds. The two devices can draw different
initial noise for the same seed. Capture the 100 BF16 latent tensors on A100
in a directory accessible to both hosts.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/cenkrechro_svdq/geneval100_muxic500" \
  bash scripts/run_a100.sh a100-cu124-py310 python3 -m tianyi.platforms.MUXI_C500.cenkrechro_svdq.capture_noise
```

On C500, keep `a100-noise/` under `outputs/cenkrechro_svdq/geneval100_muxic500/`.
Generate the images and score them with the CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cenkrechro_svdq
```

Use `--score-only` to rescore existing images. For all 553 prompts, add
`--full` to both commands and change the capture directory to
`outputs/cenkrechro_svdq/geneval553_muxic500`.

### USO on C500

Use the [USO setup](../../tianyi/platforms/MUXI_C500/uso/README.md#inference).
The first 100 prompts use seeds 42–141 and one fixed portrait. The VAE starts
from seed 8543708726331915 and advances the Philox offset by four per image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uso
```

The paired A100 and C500 runs both scored **0.91875** with identical
per-image decisions. The earlier A100 score of 0.0625 predates this
paired run.

### UNO on C500

The [UNO runner](../../tianyi/platforms/MUXI_C500/uno/README.md) uses the
[same reference mapping as A100](uno_coco_references.jsonl). The evaluator
downloads 93 individual COCO val2014 photos and builds seven two-object
references from pairs of crops. It uses seeds 42–141 for the initial noise.
The VAE also samples from the device's default random stream, so the seed
alone does not reproduce every pixel.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uno
```

GenEval averages the single-object and two-object accuracies equally.
C500 scored 73/80 and 11/20, giving **0.73125**. The paired A100 reference
for this C500 evaluation scored 77/80 and 11/20, giving **0.75625**.
The earlier A100 score of 0.2375 belongs to a separate run.

### AltDiffusion on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/alt_diffusion/README.md#inference).
The runner uses the first 100 prompts and the same FP16 weights,
50 PNDM steps, guidance 7.5 and CPU seeds 42–141 as the A100 runner.
GenEval runs the detector on C500 and averages the accuracies for the
80 single-object and 20 two-object prompts with equal weight.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model alt_diffusion
```

C500 scored 70/80 and 4/20 for an overall score of **0.5375**.
A100 scored 68/80 and 5/20 for **0.55**.

### AltDiffusion-m9 on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/alt_diffusion_m9/README.md#inference)
uses 25 DPM-Solver++ steps with guidance 7.5 and the bundled safety checker.
Generate the first 100 images at 512 × 512 with CPU seeds 42–141, then
score them on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model alt_diffusion_m9
```

### Grapefruit v3.1 on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/grapefruit_v3_1/README.md#inference).
The runner uses 50 DDIM steps and guidance 7.5 for the first 100 prompts,
then scores the 512 × 512 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model grapefruit_v3_1
```

### F-Lite on C500

Complete the [F-Lite setup](../../tianyi/platforms/MUXI_C500/f_lite/README.md#inference)
and run the first 100 GenEval prompts with seeds 42–141. The CPU scorer
averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model f_lite
```

F-Lite scored **0.7375** on C500 and **0.73125** on A100.

### MistoLine FLUX.dev on C500

Follow the [MistoLine setup](../../tianyi/platforms/MUXI_C500/mistoline_flux_dev/README.md#inference).
The [COCO mapping](coco_val2014.jsonl) provides 93 individual photos and
seven pairs of crops. The runner builds each composite before extracting
the PiDiNet outline and uses seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mistoline_flux_dev
```

The CPU scorer reported **0.24375** on C500 and **0.25** on A100.

### Z-Image-Turbo Children’s Drawings on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/z_image_turbo_childrens_drawings/README.md#inference).
The evaluator uses the first 100 prompts, CPU seeds 42–141 and LoRA scale 1.
It generates 512 × 512 images in eight steps with guidance 0, then runs the
GenEval detector on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_childrens_drawings
```

### Pony V7 Base on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/pony_v7_base/README.md#inference).
The evaluator runs the first 100 prompts with seeds 42–141, 50 Euler steps,
the simple schedule and CFG 3.5. It scores the 1024 × 1024 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_v7_base
```

### Ideogram 4 FP8 on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/ideogram_4_fp8/README.md#inference).
The runner uses CPU seeds 42–141, 50 FlowMatch Euler steps and guidance 7.5.
GenEval scores the first 100 images on CPU at 512 × 512.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_fp8
```

### KREA Aesthetic ControlNet on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/krea_aesthetic_controlnet/README.md#inference).
Use the edges of the original `krea.jpg` for all 553 prompts. The runner
uses seeds 42–594, 20 Euler ancestral steps, guidance 4 and ControlNet
strength 1. GenEval scores the six categories with the GELU color classifier.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_aesthetic_controlnet --full
```

### 90s Anime Art on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/glif_90s_anime/README.md).
GenEval uses the first 100 prompts and CPU seeds 42–141. Each 1024 × 1024
image uses 28 steps, guidance 3.5 and a 256-token T5 limit. The CPU detector
scores the original single-object and two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model glif_90s_anime
```

### FLUX Realism LoRA on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/videoaditor_flux_realism/README.md#inference).
The runner generates 512 × 512 images in two steps with guidance 3.5.
GenEval scores all 553 prompts with seeds 42–594 and GELU for color checks.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model videoaditor_flux_realism --full
```

### Realistic Vision v1.3 on MetaX C500

[Realistic Vision v1.3](../../tianyi/platforms/MUXI_C500/realistic_vision_v1_3/README.md)
uses two 25-step DPM++ 2M Karras passes per prompt with guidance 7.
GenEval scores the final 1024 × 1024 images for the first 100 prompts
with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v1_3
```

### XLabs FLUX ControlNet Canny on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_canny/README.md#inference).
The evaluator downloads [COCO val2014 photos](coco_val2014.jsonl) and runs
100 prompts with seeds 42–141. The CPU detector scores 80 single-object
and 20 two-object prompts. Each group contributes half of the overall score.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny
```

### Realistic Vision v5.0 on MetaX C500

[Realistic Vision v5.0](../../tianyi/platforms/MUXI_C500/realistic_vision_v5_0_novae/README.md)
uses 4x-UltraSharp between two 30-step Karras passes. GenEval scores the
final 1024 × 1024 image for each of the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v5_0_novae
```

### i1-3B on MetaX C500

Prepare the [i1 rounding tables](../../tianyi/platforms/MUXI_C500/i1_3b/README.md#inference).
GenEval uses the first 100 prompts without rewriting, seeds 42–141 and
one 1024 × 1024 image per prompt. The detector runs on CPU.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model i1_3b
```

### XLabs FLUX ControlNet Canny v2 on MetaX C500

Follow the [Canny v2 setup](../../tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_canny_v2/README.md#inference).
The evaluator downloads the [COCO val2014 references](coco_val2014.jsonl)
for the first 100 prompts, including seven two-object composites. With seeds
42–141 the CPU detector accepted 57/80 single-object and 5/20 two-object
images. The category mean was **0.48125** on C500 and **0.4625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny_v2
```

### XLabs FLUX IP-Adapter on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/xlabs_flux_ip_adapter/README.md#inference).
GenEval downloads 553 COCO validation references and uses seeds 42–594.
Each 512 × 512 image uses 20 steps, guidance 4, true guidance 3 and IP scale 1.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_ip_adapter --full
```

### Vishu the Cat on A100

The A100 entry defaults to 25 steps and draws noise on the GPU. For the
paired run, use the A100 loader with the [50-step configuration](../../tianyi/platforms/MUXI_C500/vishu_the_cat/config.json)
to draw noise on the CPU with seeds 42–141.

Copy `requests.jsonl` and `images/*/metadata.jsonl` from the C500 run in
`outputs/vishu_the_cat/geneval100_muxic500/` to a fresh
`outputs/vishu_the_cat/geneval100_a100/` on A100, keeping the directory
structure. Run this from the repository root on A100.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/vishu_the_cat/geneval100_a100" \
  bash scripts/run_a100.sh a100-cu124-ltx python -c '
from pathlib import Path

import torch
from tianyi.models.vishu_the_cat.infer import load_pipeline, run_cli

torch.set_num_threads(4)
config = Path("tianyi/platforms/MUXI_C500/vishu_the_cat/config.json")
run_cli(load_pipeline, config, "Vishu the Cat on A100")
' --requests /outputs/requests.jsonl
```

Copy `geneval100_a100/` back beside `geneval100_muxic500/` on the C500 host.
Score the A100 images with the same CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vishu_the_cat \
  --score-only --output-dir outputs/vishu_the_cat/geneval100_a100
```

### SRPO Refine FP8 on A100

The default A100 entry uses 28 steps at 768 × 768. For the paired run, use
the [C500 workflow](../../tianyi/platforms/MUXI_C500/srpo_refine_fp8/README.md)
on both hosts. It uses 25 Euler steps at 768 × 1024, the beta schedule,
CFG 1 and FLUX guidance 3.5.

Copy `requests.jsonl` and `images/*/metadata.jsonl` from the C500 run in
`outputs/srpo_refine_fp8/geneval100_muxic500/` to a fresh
`outputs/srpo_refine_fp8/paired/geneval100/` on A100, keeping the directory
structure. From the repository root on A100, generate the images and score them.

```sh
base="$PWD/outputs/srpo_refine_fp8/paired"
TIANYI_OUTPUT_DIR="$base/geneval100" bash scripts/run_a100.sh a100-cu124-ltx \
  python -m tianyi.platforms.MUXI_C500.srpo_refine_fp8.infer --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model srpo_refine_fp8 --score-only --output-dir "$base"
```

Both runs scored 0.8875, with 78 of 80 single-object prompts and 16 of 20
two-object prompts correct.

### Matching C500 sampling on A100

For the models below, use the same Python module on both hosts. The
standalone A100 launchers use different defaults.

| Model directory | Settings for the paired run |
| --- | --- |
| `nai_anime_v1_full` | `clip_skip=2`, 20 DDIM steps, guidance 7.5, FP16 |
| `sd35_large_photorealistic_lora` | 960 × 1280, 24 steps, guidance 4, BF16, fused LoRA at scale 1 |
| `shakker_awportrait_fl` | 768 × 1024, 24 steps, guidance 3.5, BF16 |

After the C500 evaluation, copy `requests.jsonl` and `images/*/metadata.jsonl`
from `outputs/<model>/geneval100_muxic500/` to a new
`outputs/<model>/geneval100_a100/` on A100. Preserve the subdirectories.
Set `model` to the directory name from the table and run from the repository root.

```bash
model=nai_anime_v1_full
TIANYI_OUTPUT_DIR="$PWD/outputs/$model/geneval100_a100" \
  bash scripts/run_a100.sh a100-cu124-py310 python3 \
  -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
```

Copy `geneval100_a100/` back alongside `geneval100_muxic500/` on C500.
Use the same model name to score the A100 images with the CPU detector.

```bash
model=nai_anime_v1_full
python3 -m evaluation.geneval.evaluate_MUXIC500 --model "$model" \
  --score-only --output-dir "outputs/$model/geneval100_a100"
```

### Paired Shakker FLUX runs on A100

For the 100-prompt models below, generate the C500 images first. Copy
`outputs/<model>/geneval100_muxic500/` to the same path on the A100 host.
The paired run uses the C500 module on both hosts so that the LoRA fusion,
BF16 weights and 24 sampling steps match. The standalone A100 launchers
on this branch use FP16 and 28 steps.

| Model | A100 environment | GenEval detector |
| --- | --- | --- |
| `shakker_flux_add_details` | BF16 FLUX | C500 |
| `shakker_flux_antiblur` | BF16 FLUX | C500 |
| `shakker_flux_live_3d` | Python 3.10 | CPU |
| `shakker_flux_creative_template` | Python 3.10 | CPU |
| `shakker_flux_vector_journey` | Python 3.10 | CPU |

For BF16 FLUX, use the [A100 image with the FLUX LoRA dependencies](https://github.com/ACA-Lab/Tianyi/blob/216217c636e8cb544e11cb3aa358ffa61dd7b976f8b6626a1f3c855f0d580cc7/dockerfiles/Dockerfile_a100_cu124#L419-L423).
For the standard Python 3.10 image, omit the `env PYTHONPATH=...` line.
Run from the repository root on A100 with a fresh output directory.

```bash
model=shakker_flux_add_details
base="$PWD/outputs/$model"
mkdir "$base/geneval100_a100"
(cd "$base/geneval100_muxic500" && cp --parents requests.jsonl images/*/metadata.jsonl "$base/geneval100_a100/")
TIANYI_OUTPUT_DIR="$base/geneval100_a100" bash scripts/run_a100.sh a100-cu124-py310 \
  env PYTHONPATH=/opt/tianyi/flux-lora-bf16:/opt/tianyi/diffusers039 \
  python3 -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
```

Copy `geneval100_a100/` back beside `geneval100_muxic500/` on C500.
Set `model` to the same directory name and score the A100 images with
the same detector as the C500 images.

```bash
model=shakker_flux_add_details
python3 -m evaluation.geneval.evaluate_MUXIC500 --model "$model" \
  --score-only --output-dir "outputs/$model/geneval100_a100"
```

### XLabs FLUX Anime LoRA on C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/xlabs_flux_lora_anime/README.md)
to prepare the noise table. The XLabs sampler uses the original anime adapter,
25 steps and guidance 4 at 1024 × 1024. GenEval runs the first 100 prompts with
seeds 42–141 and averages the two category accuracies on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_lora_anime
```

### Color-Canny ControlNet on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/color_canny_controlnet/README.md)
uses the first 100 GenEval prompts and their COCO val2014 photos.
Seven two-object prompts use a composite of two crops. The detector scores
the generated images against the original prompts and averages the two
groups' accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model color_canny_controlnet
```

### Pixel Art XL on MetaX C500

Follow the [Pixel Art XL setup](../../tianyi/platforms/MUXI_C500/pixel_art_xl/README.md#inference) to select a card. Generate the first 100 prompts at 1024 × 1024 with the SDXL 0.9 VAE, 50 Euler steps and guidance 7.5. The CPU scorer uses the full-resolution images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_art_xl
```

### PVC v2 on MetaX C500

Follow the [PVC v2 setup](../../tianyi/platforms/MUXI_C500/pvc/README.md#inference) and run all 553 prompts. GenEval averages the six category accuracies and uses OpenCLIP ViT-L/14 with GELU for the color tasks.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pvc --full
```

With 20 DPM++ 2M Karras steps and guidance 7, A100 scored **0.192839** and C500 scored **0.188729**. The [original A100 preset](../../tianyi/models/pvc/README.md) uses 50 DDIM steps and guidance 7.5 on 100 prompts.

### Nucleus-Image on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/nucleus_image/README.md#inference).
Both platforms generate 1024 × 1024 images in BF16 with 50 flow-matching
Euler steps and guidance 4.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nucleus_image
```

The CPU evaluator counted 79/80 single-object and 18/20 two-object prompts
correct on C500. The mean of the two accuracies was **0.94375** on C500
and **0.975** on A100.

### SDXL EcomID on MetaX C500

Follow the [EcomID setup](../../tianyi/platforms/MUXI_C500/ecomid_sdxl/README.md#inference).
Each of the first 100 prompts uses the author's `21.png` and one seed from
42 to 141. The CPU detector scores the generated images. The mean of the
single-object and two-object scores was 0.28125 on C500 and 0.2875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ecomid_sdxl
```

### fofr SDXL Emoji on MetaX C500

[fofr SDXL Emoji](../../tianyi/platforms/MUXI_C500/fofr_sdxl_emoji/README.md)
uses the first 100 GenEval prompts with seeds 42–141 and LoRA scale 0.8.
The CPU detector scores the generated images against the original metadata.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_sdxl_emoji
```

### AWPortrait XL on MetaX C500

[AWPortrait XL](../../tianyi/platforms/MUXI_C500/awportrait_xl/README.md)
uses the author's 30-step DPM++ 2M Karras settings on both platforms.
For the paired A100 run, use the [A100 entry at b9b325ac9](https://github.com/ACA-Lab/Tianyi/tree/b9b325ac9b4a0fbb74486882f8b6e344aacf77bd484ff3f62eb0ce161fd4633b/tianyi/models/awportrait_xl).
The standalone A100 entry on this branch uses a different 512 × 512 preset.
The paired A100 score was 0.84375. With the same 100 prompts and CPU seeds, C500 passed
79 of 80 single-object prompts and 13 of 20 two-object prompts for a
category mean of 0.81875.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model awportrait_xl
```

### PixArt-Sigma XL/2 1024 MS on MetaX C500

[PixArt-Sigma](../../tianyi/platforms/MUXI_C500/pixart_sigma_xl_2_1024_ms/README.md)
generates one image per prompt. The CPU detector accepted 79 of 80
single-object images and 13 of 20 two-object images. All 100 decisions
matched the A100 results.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_xl_2_1024_ms
```

### MIX-Pro V4 on MetaX C500

[MIX-Pro V4](../../tianyi/platforms/MUXI_C500/mix_pro_v4/README.md)
runs 20 DPM++ 2M Karras steps at 512 × 768 with guidance 7, then
refines the enlarged image for eight steps at strength 0.5. GenEval
scores the 1024 × 1536 images for the first 100 prompts with CPU seeds
42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mix_pro_v4
```

### Graphic Novel Illustration on MetaX C500

[Graphic Novel Illustration](../../tianyi/platforms/MUXI_C500/graphic_novel_illustration/README.md)
generates one 512 × 512 image per prompt. The first 100 prompts use CPU seeds 42–141,
20 Euler steps and guidance 5. The launcher prefixes each prompt with
`graphic novel illustration` and disables watermarking.
The CPU evaluator reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model graphic_novel_illustration
```

### Shuttle Jaguar on MetaX C500

[Shuttle Jaguar](../../tianyi/platforms/MUXI_C500/shuttle_jaguar/README.md)
generates the first 100 images with CPU seeds 42–141. Each 1024 × 1024
image takes four steps in BF16 with guidance 3.5. GenEval scores the
80 single-object and 20 two-object prompts on CPU and averages their accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_jaguar
```

### Ideogram 4 NF4 on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ideogram_4_nf4/README.md#inference)
for model access and the shared noise lookup table. The first 100 prompts
use seeds 42–141, 24 steps and guidance 7 at 512 × 512. The CPU scorer
accepted 28 of 80 single-object images and 2 of 20 two-object images.
The mean of the two accuracies was 0.225 on C500 and 0.21875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_nf4
```

### Ideogram 4 Unconditional LoRA on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ideogram_4_unconditional_lora/README.md#inference)
for the base model, adapter and sampling table. The first 100 prompts use
seeds 42–141, 50 steps and guidance 7.5 at 512 × 512. GenEval scores the
images on CPU and averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_unconditional_lora
```

### PixArt-Sigma 900M on MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/pixart_sigma_900m/README.md#inference), then run from the repository root.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_900m
```

The first 100 prompts use seeds 42–141. GenEval scores the images on CPU and averages the two category accuracies. The C500 run scored 79/80 on single objects and 15/20 on two objects, for an overall score of 0.86875. The A100 score was 0.875.

### Van Gogh Diffusion on MetaX C500

Follow the [Van Gogh Diffusion setup](../../tianyi/platforms/MUXI_C500/van_gogh_diffusion/README.md#inference)
and keep `MUXI_RENDER_DEVICE` set. The launcher
generates one image for each of the first 100 prompts with seeds 42–141.
The detector runs on the C500. GenEval reports the mean of the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model van_gogh_diffusion
```

### Baka Diffusion on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/baka_diffusion/README.md#inference)
and run the command below from the repository root. It generates one
512 × 512 image per prompt and scores all 100 images on the selected card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model baka_diffusion
```

GenEval averages single-object and two-object accuracy. The overall score
was **0.7375** on C500 and **0.70625** on A100.

## Anime Kawai Diffusion on MetaX C500

The [28-step pipeline](../../tianyi/platforms/MUXI_C500/anime_kawai_diffusion/README.md)
uses guidance 7.5 and Diffusers’ `clip_skip=1` with an empty negative prompt.
Run the first 100 GenEval prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_kawai_diffusion
```

## Miorine Rembran LoRA on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/ikuseiso_miorine_lora/README.md)
loads the Miorine adapter from ikuseiso’s collection. It uses the same
100 prompts, CPU seeds 42–141, 50 PNDM steps and guidance 7.5 as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ikuseiso_miorine_lora
```

GenEval averaged the two category accuracies. The overall score was
0.6000 on C500 and 0.6250 on A100.

## Z-Image-Turbo Training Adapter v2 on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/z_image_turbo_training_adapter/README.md)
uses the v2 adapter at strength 1, 24 steps and guidance 2.5.
Run the first 100 GenEval prompts at 512 × 512 with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_training_adapter
```

## Technically Color for Z-Image-Turbo on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/z_image_turbo_technically_color/README.md)
uses the 2,000-step LoRA checkpoint at strength 1, eight steps and guidance 0.
Run the first 100 GenEval prompts at 512 × 512 with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_technically_color
```

## Bonsai Image Ternary 4B MLX on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/bonsai_image_ternary_4b_mlx/README.md)
uses the packed MLX checkpoint with MACA projections and CPU decoding.
Run the first 100 prompts at 1024 × 1024 with four FlowMatch Euler steps,
guidance 1 and seeds 42–141. GenEval scores the images on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_ternary_4b_mlx
```

## Krea 2 Raw LoRAs on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/krea_2_raw_loras/README.md)
uses the A_J_Lee adapter at strength 0.8, 28 steps and guidance 4.
Run the first 100 GenEval prompts at 512 × 512 with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_raw_loras
```

## Haru no Sumi on MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/haru_no_sumi/README.md#inference)
to prepare the shared noise table. The C500 generates the first 100 images
with seeds 42–141. GenEval runs on CPU and averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model haru_no_sumi
```

### Illustrious XL v0.1 on MetaX C500

[Illustrious XL v0.1](../../tianyi/platforms/MUXI_C500/illustrious_xl_v0_1/README.md)
uses 24 Euler ancestral steps at 512 × 512 and guidance 7.5.
Run the first 100 prompts with CPU seeds 42–141 and score the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_xl_v0_1
```

### HDM XUT 340M Anime on MetaX C500

Follow the [HDM XUT setup](../../tianyi/platforms/MUXI_C500/hdm_xut_340m_anime/README.md#inference).
Keep the 100 prompts in their original order so the TREAD token selections
advance continuously. The runner uses CPU noise seeds 42–141, 50 FlowMatch
steps and guidance 7.5 at 512 × 512. With the TREAD stream initialized to 42
on both platforms, each scored 0.00625. Each detector run accepted one
single-object image, at different prompt indices.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hdm_xut_340m_anime
```

### Chroma1 Base on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/chroma1_base/README.md#inference).
The first 100 prompts use CPU seeds 42–141, 50 FlowMatch Euler steps and
guidance 7.5. The detector accepted 42 of 80 single-object images and 9 of 20
two-object images on C500. Mean category accuracy was 0.48750 on C500 and
0.48125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_base
```

## Golf Course Generator on MetaX C500

Run [Golf Course Generator](../../tianyi/platforms/MUXI_C500/golf_course_generator/README.md)
on the first 100 GenEval prompts with seeds 42–141. The model uses
25 PNDM steps at 512 × 512 and guidance 7.5. The detector runs on C500.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model golf_course_generator
```

## Blue Pencil v9b on MetaX C500

Run [Blue Pencil v9b](../../tianyi/platforms/MUXI_C500/blue_pencil_v9b/README.md)
on the first 100 GenEval prompts with seeds 42–141. The model uses
20 DDIM steps with eta 0 at 512 × 512 and guidance 7.5. The detector runs on C500.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model blue_pencil_v9b
```

## Kukicha on MetaX C500

Run [Kukicha](../../tianyi/platforms/MUXI_C500/kukicha/README.md)
with 20 DDIM steps with eta 0 and guidance 7.5 at 512 × 512. GenEval uses seeds
42–141 for the first 100 prompts. The CPU detector scores the images.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kukicha
```

## Midjourney v6 LoRA on MetaX C500

Run [Midjourney v6 LoRA](../../tianyi/platforms/MUXI_C500/midjourney_v6_lora/README.md)
with 20 PNDM steps and guidance 7.5 at 512 × 512. GenEval uses seeds
42–141 for the first 100 prompts. The CPU detector scores the images.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_v6_lora
```

## MMD V1-18 Model Merge Alpha on MetaX C500

Run [MMD V1-18 Model Merge Alpha](../../tianyi/platforms/MUXI_C500/mmd_v1_18_alpha/README.md)
with 30 DPM++ steps with Karras sigmas and guidance 7 at 512 × 512. GenEval uses seeds
42–141 for the first 100 prompts. The CPU detector scores the images.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mmd_v1_18_alpha
```

## Sketchstyle Cutesexyrobutts on MetaX C500

Run [Sketchstyle](../../tianyi/platforms/MUXI_C500/sketchstyle_cutesexyrobutts/README.md)
with the first 100 GenEval prompts and seeds 42–141. The C500 scores the
80 single-object and 20 two-object images with Mask2Former. The overall
score averages the two group accuracies with equal weight.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sketchstyle_cutesexyrobutts
```

The A100 score was 0.42500. Three C500 runs with the same settings scored
0.45000, 0.36875 and 0.44375. Only the third run fell within 5% of A100.

## Microscopic Diffusion on MetaX C500

[Set up the model](../../tianyi/platforms/MUXI_C500/microscopic_diffusion/README.md#inference).
The runner adds `Microscopic` to the first 100 prompts for generation.
Use the same prefix when generating the A100 reference images. The CPU
detector uses the original GenEval metadata on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model microscopic_diffusion
```

## Segmind Vega on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/segmind_vega/README.md#inference).
The evaluator runs the first 100 prompts at 512 × 512 with CPU seeds 42–141,
50 Euler steps and guidance 7.5. The overall score is the mean of the
accuracies for 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmind_vega
```

## Juggernaut XL Lightning on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/juggernaut_xl_lightning/README.md#inference)
and run the first 100 GenEval prompts with CPU seeds 42–141. Both platforms
scored 0.875 with the six-step configuration.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_lightning
```

The standalone A100 example uses 50 Euler steps at 512 × 512 with guidance
7.5. For a matched run, use the [six-step configuration](../../tianyi/platforms/MUXI_C500/juggernaut_xl_lightning/config.json)
on both hosts. The Python entry point calls the A100 loader with
`DPMSolverSinglestepScheduler`, Karras sigmas, guidance 1.8 and 1024 × 1024
output.

On the A100 host, run these commands from the same branch.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/juggernaut-lightning-a100"
python3 - <<'PY'
import os
from pathlib import Path

from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-py310 python3 -m \
  tianyi.platforms.MUXI_C500.juggernaut_xl_lightning.infer \
  --requests /outputs/requests.jsonl
```

Make the generated directory available at `outputs/juggernaut-lightning-a100`
on the C500 host. Score those images with the same CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_lightning \
  --score-only --output-dir outputs/juggernaut-lightning-a100
```

## Proteus v0.4 on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/proteus_v0_4/README.md#inference)
and run the first 100 GenEval prompts with GPU seeds 42–141.
GenEval scored 0.85000 on A100 and 0.85000 on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_4
```

The standalone A100 example uses the same sampling settings with the built-in VAE.
For a matched run, use the [configuration](../../tianyi/platforms/MUXI_C500/proteus_v0_4/config.json)
on both hosts. It selects the author's FP16 VAE, 20 KDPM2 ancestral
steps, guidance 4 and 1024 × 1024 output.

On A100, run the same entry point from this branch. It uses the A100
SDXL loader and reads the sampling settings from the linked configuration.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/proteus-04-a100"
python3 - <<'PY'
import os
from pathlib import Path

from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-py310 python3 -m \
  tianyi.platforms.MUXI_C500.proteus_v0_4.infer \
  --requests /outputs/requests.jsonl
```

Make the generated directory available at `outputs/proteus-04-a100`
on the C500 host. Score those images with the same CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_4 \
  --score-only --output-dir outputs/proteus-04-a100
```

## Proteus v0.3 on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/proteus_v0_3/README.md#inference)
and run the first 100 GenEval prompts with CPU seeds 42–141. The
[configuration](../../tianyi/platforms/MUXI_C500/proteus_v0_3/config.json)
uses the author's FP16 VAE, 20 KDPM2 ancestral steps, guidance 7 and
1024 × 1024 output.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_3
```

On A100, run the same entry point from this branch. It uses the A100
SDXL loader and reads the sampling settings from the linked configuration.

```sh
export TIANYI_OUTPUT_DIR="$PWD/outputs/proteus-03-a100"
python3 - <<'PY'
import os
from pathlib import Path

from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PY
bash scripts/run_a100.sh a100-cu124-py310 python3 -m \
  tianyi.platforms.MUXI_C500.proteus_v0_3.infer \
  --requests /outputs/requests.jsonl
```

Make the generated directory available at `outputs/proteus-03-a100`
on the C500 host. Score those images with the same GPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_3 \
  --score-only --output-dir outputs/proteus-03-a100
```

## OpenDalle on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/opendalle/README.md#inference)
and run the first 100 GenEval prompts with CPU seeds 42–141.
The [sampling settings](../../tianyi/platforms/MUXI_C500/opendalle/config.json)
match A100 with 35 DPM2 steps, guidance 7.5, 1024 × 1024 output and Karras
sigmas disabled.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model opendalle
```

## ChenkinNoob XL on C500

Run the first 100 GenEval prompts with GPU seeds 42–141. The A100 and
C500 runs use Euler ancestral, 28 steps, guidance 5.5 and 1024 × 1024
images. Both use FP16 for denoising and FP32 for VAE decoding.

[ChenkinNoob XL v0.2](../../tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_2/README.md) scored 0.66250 on A100 and 0.65625 on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_2
```

### Matched A100 run

The standalone A100 examples use Euler. To compare the same sampler, run
the C500 entry point on A100 with the model name from the command above.
It uses the A100 SDXL loader with the author's Euler ancestral sampler.

```sh
model=chenkinnoob_xl_v0_2
export TIANYI_OUTPUT_DIR="$PWD/outputs/$model-a100"
python3 - <<'PYTHON'
import os
from pathlib import Path

from evaluation.geneval.evaluate import load_prompts, write_requests

output = Path(os.environ["TIANYI_OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)
write_requests(output, load_prompts(100))
PYTHON
bash scripts/run_a100.sh a100-cu124-py310 python3 -m \
  "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
```

Copy the output directory to the same relative path on the C500 host
and score the A100 images with the same CPU detector.

```sh
model=chenkinnoob_xl_v0_2
python3 -m evaluation.geneval.evaluate_MUXIC500 --model "$model" \
  --score-only --output-dir "outputs/$model-a100"
```

## SPO SDXL 4k-p 10ep on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/spo_sdxl_4k_10ep/README.md#inference).
The first 100 prompts use CPU seeds 42–141, 50 Euler steps, guidance 7.5
and 512 × 512 output. The CPU detector scores the saved PNGs.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spo_sdxl_4k_10ep
```

The C500 run matched 60 of 80 single-object prompts and 3 of 20
two-object prompts. The mean of the two category accuracies was **0.4500**.
The [A100 run](../../tianyi/models/spo_sdxl_4k_10ep/README.md) scored **0.4625**.

## Shakker FLUX Union Pro 2.0 on C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/shakker_flux_union_pro_2/README.md#inference).
The first 100 GenEval prompts use seeds 42–141 and the same 512 × 768
Canny condition. The pipeline runs 30 steps at guidance 3.5, with
ControlNet strength 0.7 for the first 80% of the steps.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_union_pro_2
```

The CPU detector accepted 6 of 80 single-object images and 0 of 20
two-object images. The category mean was **0.0375**, matching the
[A100 evaluation](../../tianyi/models/shakker_flux_union_pro_2/README.md).

### FLUX President K-DJ on C500

The [President K-DJ runner](../../tianyi/platforms/MUXI_C500/openfree_flux_president_k_dj/README.md)
appends ` president_K_DJ` to each of the first 100 prompts and generates
1024 × 1024 images with CPU seeds 42–141. GenEval scores both object groups on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_k_dj
```

### FLUX String Sandal on C500

The [String Sandal runner](../../tianyi/platforms/MUXI_C500/openfree_flux_string_sandal/README.md)
appends ` SS` to each of the first 100 prompts and generates
1024 × 1024 images with CPU seeds 42–141. GenEval scores both object groups on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_string_sandal
```

### XLabs FLUX Realism on C500

Prepare the [shared noise table](../../tianyi/platforms/MUXI_C500/xlabs_flux_realism_lora/README.md#inference)
before running GenEval. The sampler generates one 1024 × 768 image per
prompt in 50 steps with guidance 4. The CPU evaluator scores the first
100 images in two object categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_realism_lora
```

### FLUX President PJH on C500

The [President PJH runner](../../tianyi/platforms/MUXI_C500/openfree_flux_president_pjh/README.md)
appends ` president_PJH` to each of the first 100 prompts and generates
1024 × 1024 images with CPU seeds 42–141. GenEval scores both object groups on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_pjh
```

### SANA-1600M 1024px on C500

Prepare the [SANA rounding tables](../../tianyi/platforms/MUXI_C500/sana_1600m_1024/README.md)
before running the first 100 prompts. The sampler uses 20 steps, guidance 4.5
and seeds 42–141. The detector runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sana_1600m_1024
```

### Qwen-Image HeadshotX on MetaX C500

[HeadshotX](../../tianyi/platforms/MUXI_C500/qwen_image_headshotx/README.md)
generates one 1024 × 1024 image for each of the first 100 prompts. It uses
50 steps, true CFG 4, LoRA weight 1 and CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_headshotx
```

### Shou Xin on MetaX C500

[Shou Xin](../../tianyi/platforms/MUXI_C500/shou_xin/README.md) adds the
pencil sketch trigger automatically. Generate one 512 × 512 image for each
of the first 100 prompts with CPU seeds 42–141, 20 steps and guidance 3.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shou_xin
```
