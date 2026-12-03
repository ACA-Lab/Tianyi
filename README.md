# Tianyi

Tianyi provides A100 inference code and reproducible evaluations for generative models. Model-specific code lives under `tianyi/models/`. Benchmarks live under `evaluation/`.

| Model | Inference | Evaluation | Archived score |
| --- | --- | --- | ---: |
| [HighRiseMixV2 (M000001)](tianyi/models/highrise_mix/) | [infer.py](tianyi/models/highrise_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [LiveArcaMix (M000002)](tianyi/models/live_arca_mix/) | [infer.py](tianyi/models/live_arca_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60000 |
| [Dungeons-and-Diffusion (M000003)](tianyi/models/dungeons_and_diffusion/) | [infer.py](tianyi/models/dungeons_and_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [LTX 2.3 Audio Reactive (M000004)](tianyi/models/ltx_audio_reactive/) | [infer.py](tianyi/models/ltx_audio_reactive/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.78671 |
| [Qwen-Image-Edit-2511-FP8 (M000005)](tianyi/models/qwen_image_edit_2511_fp8/) | [infer.py](tianyi/models/qwen_image_edit_2511_fp8/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.594 |
| [DDPM MNIST (M000006)](tianyi/models/ddpm_mnist/) | [infer.py](tianyi/models/ddpm_mnist/infer.py) | [evaluate.py · MNIST feature KID](evaluation/mnist_kid/evaluate.py) | 62.8594336770474 |
| [Vintedois Diffusion v0.1 (M000007)](tianyi/models/vintedois_diffusion_v0_1/) | [infer.py](tianyi/models/vintedois_diffusion_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.65 |
| [Vintedois Diffusion v0.2 (M000008)](tianyi/models/vintedois_diffusion_v0_2/) | [infer.py](tianyi/models/vintedois_diffusion_v0_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5375 |
| [LHM-1B native (M000009)](tianyi/models/lhm_1b/) | [infer.py](tianyi/models/lhm_1b/infer.py) | [evaluate.py · HSRD front-view CLIP](evaluation/hsrd_appearance/evaluate.py) | 0.7159239649772644 |
| [LHM-1B-HF (M000010)](tianyi/models/lhm_1b_hf/) | [infer.py](tianyi/models/lhm_1b_hf/infer.py) | [evaluate.py · HSRD front-view CLIP](evaluation/hsrd_appearance/evaluate.py) | 0.7188012599945068 |
| [3DTopia-XL (M000012)](tianyi/models/threedtopia_xl/) | [infer.py](tianyi/models/threedtopia_xl/infer.py) | [evaluate.py · GSO 5-object Chamfer-L2](evaluation/gso_geometry/evaluate.py) | 0.13387304688387253 |
| [FLUX.1 Kontext Dev FP8 (M000013)](tianyi/models/flux1_kontext_dev_fp8/) | [infer.py](tianyi/models/flux1_kontext_dev_fp8/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.746 |
| [Krea Realtime Video FP8 (M000014)](tianyi/models/krea_realtime_video_fp8/) | [infer.py](tianyi/models/krea_realtime_video_fp8/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.709671 |
| [PhyMotion Causal Forcing (M000015)](tianyi/models/phymotion_causal_forcing/) | [infer.py](tianyi/models/phymotion_causal_forcing/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.726349 |
| [CogVideoX Disney 3000 (M000016)](tianyi/models/cogvideox_disney_3000/) | [infer.py](tianyi/models/cogvideox_disney_3000/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.650829 |
| [CogVideoX Disney 4000 (M000017)](tianyi/models/cogvideox_disney_4000/) | [infer.py](tianyi/models/cogvideox_disney_4000/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.612226 |
| [HunyuanVideo Tuxemons (M000018)](tianyi/models/hunyuanvideo_tuxemons/) | [infer.py](tianyi/models/hunyuanvideo_tuxemons/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.586066 |
| [LTX-Video 0.9.1 (M000019)](tianyi/models/ltx_video_0_9_1/) | [infer.py](tianyi/models/ltx_video_0_9_1/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.592162 |
| [Fable 5 LTX 2.3 (M000020)](tianyi/models/fable5_ltx/) | [infer.py](tianyi/models/fable5_ltx/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.707186 |
| [LTX 2.3 Distilled Q6_K (M000022)](tianyi/models/ltx_distilled_gguf/) | [infer.py](tianyi/models/ltx_distilled_gguf/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.644847 |
| [Wan 2.2 Bernini FP8 (M000025)](tianyi/models/wan22_bernini_fp8/) | [infer.py](tianyi/models/wan22_bernini_fp8/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.781802 |
| [Anything-Preservation (M000032)](tianyi/models/anything_preservation/) | [infer.py](tianyi/models/anything_preservation/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.62500 |
| [FLUX CineStill (M000034)](tianyi/models/flux_cinestill/) | [infer.py](tianyi/models/flux_cinestill/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9437500000000001 |
| [Anything v3.0 (M000035)](tianyi/models/anything_v3/) | [infer.py](tianyi/models/anything_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [LTX 2.3 10Eros LoRA (M000036)](tianyi/models/ltx_10eros/) | [infer.py](tianyi/models/ltx_10eros/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.791082 |
| [Stable Diffusion 2.1 Base (M000042)](tianyi/models/stable_diffusion_2_1_base/) | [infer.py](tianyi/models/stable_diffusion_2_1_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6499999999999999 |
| [Stable Diffusion 3.5 Large (M000043)](tianyi/models/stable_diffusion_3_5_large/) | [infer.py](tianyi/models/stable_diffusion_3_5_large/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9 |
| [Stable Diffusion v1.5 Img2Img (M000044)](tianyi/models/stable_diffusion_v1_5_img2img/) | [infer.py](tianyi/models/stable_diffusion_v1_5_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.464 |
| [MIX-Pro V4 (M000045)](tianyi/models/mix_pro_v4/) | [infer.py](tianyi/models/mix_pro_v4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [AiArtLab SDXS-1B (M000046)](tianyi/models/sdxs_1b/) | [infer.py](tianyi/models/sdxs_1b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.54375 |
| [AIdeaLab-VideoJP (M000047)](tianyi/models/aidealab_videojp/) | [infer.py](tianyi/models/aidealab_videojp/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.387223 |
| [AnimeGen T2V (M000049)](tianyi/models/animegen_t2v/) | [infer.py](tianyi/models/animegen_t2v/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.712843 |
| [AB4.5 (M000051)](tianyi/models/ab4_5/) | [infer.py](tianyi/models/ab4_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7 |
| [Cool Japan Diffusion 2.1.0 (M000052)](tianyi/models/cool_japan_diffusion_2_1_0/) | [infer.py](tianyi/models/cool_japan_diffusion_2_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.45 |
| [Cool Japan Diffusion for Learning 2.0 (M000053)](tianyi/models/cool_japan_diffusion_for_learning_2_0/) | [infer.py](tianyi/models/cool_japan_diffusion_for_learning_2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.662500 |
| [Emi (M000054)](tianyi/models/emi/) | [infer.py](tianyi/models/emi/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.600000 |
| [Picasso Diffusion 1.1 (M000055)](tianyi/models/picasso_diffusion_1_1/) | [infer.py](tianyi/models/picasso_diffusion_1_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.2375 |
| [FLUX.1 Lumière Alpha (M000061)](tianyi/models/flux_lumiere_alpha/) | [infer.py](tianyi/models/flux_lumiere_alpha/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8875 |
| [AnimeBackgroundGAN-Hosoda (M000064)](tianyi/models/anime_background_gan_hosoda/) | [infer.py](tianyi/models/anime_background_gan_hosoda/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.346 |
| [AnimeBackgroundGAN-Miyazaki (M000065)](tianyi/models/anime_background_gan_miyazaki/) | [infer.py](tianyi/models/anime_background_gan_miyazaki/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.354 |
| [AnimeBackgroundGAN-Shinkai (M000066)](tianyi/models/anime_background_gan_shinkai/) | [infer.py](tianyi/models/anime_background_gan_shinkai/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.398 |
| [SD Anime Futuristic Armor (M000067)](tianyi/models/sd_anime_futuristic_armor/) | [infer.py](tianyi/models/sd_anime_futuristic_armor/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.29375 |
| [FLUX Ghibsky Illustration LoRA (M000070)](tianyi/models/flux_ghibsky_illustration/) | [infer.py](tianyi/models/flux_ghibsky_illustration/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.84375 |
| [Wan 1.3B CausVid Musubi (M000071)](tianyi/models/wan13b_causvid_musubi/) | [infer.py](tianyi/models/wan13b_causvid_musubi/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.441623 |
| [I2VGen-XL (M000072)](tianyi/models/i2vgen_xl/) | [infer.py](tianyi/models/i2vgen_xl/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.754091 |
| [ModelScope Text-to-Video 1.7B (M000075)](tianyi/models/modelscope_text_to_video/) | [infer.py](tianyi/models/modelscope_text_to_video/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.405836 |
| [ModelScope Text-to-Video 1.7B Legacy (M000076)](tianyi/models/modelscope_text_to_video_legacy/) | [infer.py](tianyi/models/modelscope_text_to_video_legacy/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.651203 |
| [EcomXL ControlNet Inpaint (M000100)](tianyi/models/ecomxl_controlnet_inpaint/) | [infer.py](tianyi/models/ecomxl_controlnet_inpaint/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.466 |
| [Alimama FLUX.1-dev ControlNet Inpainting Beta (M000101)](tianyi/models/alimama_flux_controlnet_inpainting/) | [infer.py](tianyi/models/alimama_flux_controlnet_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.494 |
| [FLUX Turbo Alpha LoRA (M000102)](tianyi/models/flux_turbo_alpha/) | [infer.py](tianyi/models/flux_turbo_alpha/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [SDXL EcomID (M000104)](tianyi/models/ecomid_sdxl/) | [infer.py](tianyi/models/ecomid_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.2875 |
| [FLUX SRPO Rank-128 R&Q LoRA (M000106)](tianyi/models/flux_srpo_rank128_rq/) | [infer.py](tianyi/models/flux_srpo_rank128_rq/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9875 |
| [alkzar90/ddpo-aesthetic-celebahq-256 (M000110)](tianyi/models/ddpo_aesthetic_celebahq/) | [infer.py](tianyi/models/ddpo_aesthetic_celebahq/infer.py) | [evaluate.py · FFHQ Clean-FID](evaluation/clean_fid/evaluate.py) | 281.9726482933618 |
| [Lumina Next SFT (M000115)](tianyi/models/lumina_next_sft/) | [infer.py](tianyi/models/lumina_next_sft/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [Lumina Next T2I (M000116)](tianyi/models/lumina_next_t2i/) | [infer.py](tianyi/models/lumina_next_t2i/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.69375 |
| [Ghibli Characters FLUX LoRA (M000118)](tianyi/models/ghibli_characters_flux_lora/) | [infer.py](tianyi/models/ghibli_characters_flux_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.83125 |
| [Archfey Anime (M000119)](tianyi/models/archfey_anime/) | [infer.py](tianyi/models/archfey_anime/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [BandW Manga (M000120)](tianyi/models/bandw_manga/) | [infer.py](tianyi/models/bandw_manga/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875000000000001 |
| [Enna Sketch Style (M000121)](tianyi/models/enna_sketch_style/) | [infer.py](tianyi/models/enna_sketch_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [FLUX Koda (M000122)](tianyi/models/flux_koda/) | [infer.py](tianyi/models/flux_koda/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [FLUX Film Foto (M000123)](tianyi/models/flux_film_foto/) | [infer.py](tianyi/models/flux_film_foto/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7749999999999999 |
| [Frosting Lane FLUX (M000124)](tianyi/models/frosting_lane_flux/) | [infer.py](tianyi/models/frosting_lane_flux/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8375 |
| [Haunted Linework FLUX (M000125)](tianyi/models/haunted_linework_flux/) | [infer.py](tianyi/models/haunted_linework_flux/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [Midsommar Cartoon (M000128)](tianyi/models/midsommar_cartoon/) | [infer.py](tianyi/models/midsommar_cartoon/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8625 |
| [Pola Photo FLUX (M000131)](tianyi/models/pola_photo_flux/) | [infer.py](tianyi/models/pola_photo_flux/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [Softpasty FLUX Dev (M000132)](tianyi/models/softpasty_flux_dev/) | [infer.py](tianyi/models/softpasty_flux_dev/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [Softserve Anime (M000133)](tianyi/models/softserve_anime/) | [infer.py](tianyi/models/softserve_anime/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [FLUX The Point LoRA (M000134)](tianyi/models/the_point_flux/) | [infer.py](tianyi/models/the_point_flux/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.81875 |
| [ThisPerson for Qwen Image Edit 2509 (M000140)](tianyi/models/qwen_edit_thisperson/) | [infer.py](tianyi/models/qwen_edit_thisperson/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.7 |
| [RPG v4 (M000141)](tianyi/models/rpg_v4/) | [infer.py](tianyi/models/rpg_v4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [Kukicha (M000144)](tianyi/models/kukicha/) | [infer.py](tianyi/models/kukicha/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [FLUX.1-dev Abliterated (M000145)](tianyi/models/flux_1_dev_abliterated/) | [infer.py](tianyi/models/flux_1_dev_abliterated/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 1.0 |
| [FLUX.1-dev Abliterated v2 (M000146)](tianyi/models/flux_1_dev_abliterated_v2/) | [infer.py](tianyi/models/flux_1_dev_abliterated_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.03125 |
| [Genshin Landscape Diffusion (M000147)](tianyi/models/genshin_landscape_diffusion/) | [infer.py](tianyi/models/genshin_landscape_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.737500 |
| [Vishu the Cat (M000149)](tianyi/models/vishu_the_cat/) | [infer.py](tianyi/models/vishu_the_cat/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [Pattern Diffusion (M000159)](tianyi/models/pattern_diffusion/) | [infer.py](tianyi/models/pattern_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.056250 |
| [ColoringBookRedmond V2 (M000160)](tianyi/models/coloringbook_redmond_v2/) | [infer.py](tianyi/models/coloringbook_redmond_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.40625 |
| [FollowCam Redmond (M000161)](tianyi/models/followcam_redmond_wan/) | [infer.py](tianyi/models/followcam_redmond_wan/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.694287 |
| [IconsMI App Icons (M000162)](tianyi/models/iconsmi_app_icons/) | [infer.py](tianyi/models/iconsmi_app_icons/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625000 |
| [LogoRedmond V2 (M000164)](tianyi/models/logo_redmond_v2/) | [infer.py](tianyi/models/logo_redmond_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55 |
| [PixelArtRedmond (M000165)](tianyi/models/pixelart_redmond/) | [infer.py](tianyi/models/pixelart_redmond/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.0375 |
| [StickersRedmond (M000166)](tianyi/models/stickers_redmond/) | [infer.py](tianyi/models/stickers_redmond/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.3 |
| [StudioGhibli.Redmond V2 (M000167)](tianyi/models/studio_ghibli_redmond_v2/) | [infer.py](tianyi/models/studio_ghibli_redmond_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6187499999999999 |
| [Biriyani Food (M000170)](tianyi/models/biriyani_food/) | [infer.py](tianyi/models/biriyani_food/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [Shiba Dog (M000171)](tianyi/models/shiba_dog/) | [infer.py](tianyi/models/shiba_dog/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [Pony Diffusion (M000172)](tianyi/models/pony_diffusion/) | [infer.py](tianyi/models/pony_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [Pony Diffusion v2 (M000173)](tianyi/models/pony_diffusion_v2/) | [infer.py](tianyi/models/pony_diffusion_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [Pony Diffusion v4 (M000174)](tianyi/models/pony_diffusion_v4/) | [infer.py](tianyi/models/pony_diffusion_v4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [isoCities (M000175)](tianyi/models/iso_cities/) | [infer.py](tianyi/models/iso_cities/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [Ovis Image 7B (M000176)](tianyi/models/ovis_image_7b/) | [infer.py](tianyi/models/ovis_image_7b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Qwen Edit 2509 Photo to Anime (M000177)](tianyi/models/qwen_edit_photo_to_anime/) | [infer.py](tianyi/models/qwen_edit_photo_to_anime/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.698 |
| [AWPortrait XL (M000180)](tianyi/models/awportrait_xl/) | [infer.py](tianyi/models/awportrait_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Knollingcase (M000181)](tianyi/models/knollingcase/) | [infer.py](tianyi/models/knollingcase/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [AltDiffusion (M000183)](tianyi/models/alt_diffusion/) | [infer.py](tianyi/models/alt_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55 |
| [AltDiffusion-m9 (M000184)](tianyi/models/alt_diffusion_m9/) | [infer.py](tianyi/models/alt_diffusion_m9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.45 |
| [ERNIE Image (M000192)](tianyi/models/ernie_image/) | [infer.py](tianyi/models/ernie_image/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975 |
| [ERNIE Image Turbo (M000193)](tianyi/models/ernie_image_turbo/) | [infer.py](tianyi/models/ernie_image_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.94375 |
| [Cinematic Diffusion (M000196)](tianyi/models/cinematic_diffusion/) | [infer.py](tianyi/models/cinematic_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [SDXL Anime V5.2 (M000199)](tianyi/models/sdxl_anime_v52/) | [infer.py](tianyi/models/sdxl_anime_v52/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [Benjamin Paine SD 1.5 image-to-image (M000200)](tianyi/models/benjamin_paine_sd15_img2img/) | [infer.py](tianyi/models/benjamin_paine_sd15_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.506 |
| [Benjamin Paine SD 1.5 Inpainting (M000201)](tianyi/models/benjamin_paine_sd15_inpainting/) | [infer.py](tianyi/models/benjamin_paine_sd15_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.466 |
| [KoolCogVideoX-2B (M000208)](tianyi/models/kool_cogvideox_2b/) | [infer.py](tianyi/models/kool_cogvideox_2b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.658795 |
| [Helios-Base (M000211)](tianyi/models/helios_base/) | [infer.py](tianyi/models/helios_base/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.583533 |
| [Helios-Distilled (M000212)](tianyi/models/helios_distilled/) | [infer.py](tianyi/models/helios_distilled/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.314385 |
| [Helios-Mid (M000213)](tianyi/models/helios_mid/) | [infer.py](tianyi/models/helios_mid/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.302630 |
| [Golf Course Generator (M000215)](tianyi/models/golf_course_generator/) | [infer.py](tianyi/models/golf_course_generator/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [FLUX.1 Fill Dev (M000224)](tianyi/models/flux1_fill_dev/) | [infer.py](tianyi/models/flux1_fill_dev/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.496 |
| [FLUX.1 Krea Dev (M000226)](tianyi/models/flux_1_krea_dev/) | [infer.py](tianyi/models/flux_1_krea_dev/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [FLUX.1 Schnell (M000228)](tianyi/models/flux_1_schnell/) | [infer.py](tianyi/models/flux_1_schnell/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9 |
| [FLUX.2 [dev] (M000229)](tianyi/models/flux2_dev/) | [infer.py](tianyi/models/flux2_dev/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.774 |
| [black-forest-labs FLUX.2-dev-NVFP4 (M000230)](tianyi/models/flux2_dev_nvfp4_edit/) | [infer.py](tianyi/models/flux2_dev_nvfp4_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [FLUX.2 Klein 4B image editing (M000231)](tianyi/models/flux2_klein_4b_edit/) | [infer.py](tianyi/models/flux2_klein_4b_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.824 |
| [FLUX.2 Klein 4B FP8 Edit (M000232)](tianyi/models/flux2_klein_4b_fp8_edit/) | [infer.py](tianyi/models/flux2_klein_4b_fp8_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.806 |
| [FLUX.2 Klein 9B image editing (M000234)](tianyi/models/flux2_klein_9b_edit/) | [infer.py](tianyi/models/flux2_klein_9b_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.788 |
| [FLUX.2 Klein 9B FP8 (M000235)](tianyi/models/flux2_klein_9b_fp8_edit/) | [infer.py](tianyi/models/flux2_klein_9b_fp8_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [FLUX.2 Klein KV 9B image editing (M000236)](tianyi/models/flux2_klein_kv_9b_edit/) | [infer.py](tianyi/models/flux2_klein_kv_9b_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.774 |
| [black-forest-labs FLUX.2-klein-9b-nvfp4 (M000238)](tianyi/models/flux2_klein_9b_nvfp4_edit/) | [infer.py](tianyi/models/flux2_klein_9b_nvfp4_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.786 |
| [FLUX.2 Klein Base 4B image editing (M000239)](tianyi/models/flux2_klein_base_4b_edit/) | [infer.py](tianyi/models/flux2_klein_base_4b_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.712 |
| [FLUX.2 Klein Base 4B FP8 Edit (M000240)](tianyi/models/flux2_klein_base_4b_fp8_edit/) | [infer.py](tianyi/models/flux2_klein_base_4b_fp8_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.718 |
| [black-forest-labs FLUX.2-klein-base-4b-nvfp4 (M000241)](tianyi/models/flux2_klein_base_4b_nvfp4_edit/) | [infer.py](tianyi/models/flux2_klein_base_4b_nvfp4_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.718 |
| [FLUX.2 Klein Base 9B (M000242)](tianyi/models/flux2_klein_base_9b_edit/) | [infer.py](tianyi/models/flux2_klein_base_9b_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.77 |
| [FLUX.2 Klein Base 9B FP8 Edit (M000243)](tianyi/models/flux2_klein_base_9b_fp8_edit/) | [infer.py](tianyi/models/flux2_klein_base_9b_fp8_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.766 |
| [black-forest-labs FLUX.2-klein-base-9b-nvfp4 (M000244)](tianyi/models/flux2_klein_base_9b_nvfp4_edit/) | [infer.py](tianyi/models/flux2_klein_base_9b_nvfp4_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [Graphic Novel Illustration (M000246)](tianyi/models/graphic_novel_illustration/) | [infer.py](tianyi/models/graphic_novel_illustration/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [Storyboard Sketch (M000247)](tianyi/models/storyboard_sketch/) | [infer.py](tianyi/models/storyboard_sketch/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.40625 |
| [Blue Pencil v9b (M000249)](tianyi/models/blue_pencil_v9b/) | [infer.py](tianyi/models/blue_pencil_v9b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [CoMPaSS FLUX.1 (M000251)](tianyi/models/compass_flux_1/) | [infer.py](tianyi/models/compass_flux_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.83125 |
| [Boogu Image 0.1 Base (M000254)](tianyi/models/boogu_image_01_base/) | [infer.py](tianyi/models/boogu_image_01_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975 |
| [Boogu Image 0.1 Turbo (M000257)](tianyi/models/boogu_image_01_turbo/) | [infer.py](tianyi/models/boogu_image_01_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 1.0 |
| [Boogu Image 0.1 Turbo FP8 (M000258)](tianyi/models/boogu_image_01_turbo_fp8/) | [infer.py](tianyi/models/boogu_image_01_turbo_fp8/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 1.0 |
| [Ligne Claire Anime Diffusion (M000261)](tianyi/models/ligne_claire_anime_diffusion/) | [infer.py](tianyi/models/ligne_claire_anime_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.69375 |
| [Bria FIBO (M000262)](tianyi/models/bria_fibo/) | [infer.py](tianyi/models/bria_fibo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [FLUX Midjourney Anime (M000272)](tianyi/models/flux_midjourney_anime/) | [infer.py](tianyi/models/flux_midjourney_anime/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [Bullerwins FLUX.1 Kontext Q4_K_M (M000273)](tianyi/models/bullerwins_kontext_gguf/) | [infer.py](tianyi/models/bullerwins_kontext_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.678 |
| [AnimateDiff-Lightning 8-Step (M000287)](tianyi/models/animatediff_lightning_8step/) | [infer.py](tianyi/models/animatediff_lightning_8step/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.693581 |
| [Hyper-SD 8-step CFG LoRA (SDXL) (M000294)](tianyi/models/hyper_sdxl_8step_cfg/) | [infer.py](tianyi/models/hyper_sdxl_8step_cfg/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [SDXL-Lightning 4-Step UNet (M000298)](tianyi/models/sdxl_lightning_4step_unet/) | [infer.py](tianyi/models/sdxl_lightning_4step_unet/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [Animagine XL 3.0 (M000302)](tianyi/models/animagine_xl_3_0/) | [infer.py](tianyi/models/animagine_xl_3_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [Animagine XL 3.0 Base (M000303)](tianyi/models/animagine_xl_3_0_base/) | [infer.py](tianyi/models/animagine_xl_3_0_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.81875 |
| [Animagine XL 3.1 (M000304)](tianyi/models/animagine_xl_3_1/) | [infer.py](tianyi/models/animagine_xl_3_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8374999999999999 |
| [Animagine XL 4.0 (M000305)](tianyi/models/animagine_xl_4_0/) | [infer.py](tianyi/models/animagine_xl_4_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Calcuis HunyuanVideo GGUF (M000313)](tianyi/models/calcuis_hunyuan_video_gguf/) | [infer.py](tianyi/models/calcuis_hunyuan_video_gguf/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.660899 |
| [Calcuis Fast HunyuanVideo Q4_0 (M000316)](tianyi/models/calcuis_hyvid_fast_q4_0/) | [infer.py](tianyi/models/calcuis_hyvid_fast_q4_0/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.662052 |
| [Illustrious v1.1.0 (calcuis) (M000317)](tianyi/models/illustrious_v110/) | [infer.py](tianyi/models/illustrious_v110/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6 |
| [Calcuis LTXV 0.9.6 Dev F16 (M000319)](tianyi/models/calcuis_ltxv_096_dev_f16/) | [infer.py](tianyi/models/calcuis_ltxv_096_dev_f16/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.556349 |
| [Calcuis Qwen Image Edit GGUF (M000324)](tianyi/models/calcuis_qwen_image_edit_gguf/) | [infer.py](tianyi/models/calcuis_qwen_image_edit_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.762 |
| [Cosmos (M000331)](tianyi/models/cosmos/) | [infer.py](tianyi/models/cosmos/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [Hasbulla (M000332)](tianyi/models/hasbulla/) | [infer.py](tianyi/models/hasbulla/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [Zeroscope v2 576w (M000336)](tianyi/models/zeroscope_v2_576w/) | [infer.py](tianyi/models/zeroscope_v2_576w/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.636595 |
| [ceyda/butterfly_cropped_uniq1K_512 (M000338)](tianyi/models/ceyda_butterfly_gan/) | [infer.py](tianyi/models/ceyda_butterfly_gan/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 191.13469759004994 |
| [NitroSD-Realism (M000342)](tianyi/models/nitrofusion_realism/) | [infer.py](tianyi/models/nitrofusion_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [ChenkinNoob XL v0.1 (M000343)](tianyi/models/chenkinnoob_xl_v0_1/) | [infer.py](tianyi/models/chenkinnoob_xl_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.1625 |
| [ChenkinNoob XL V0.2 (M000344)](tianyi/models/chenkinnoob_xl_v0_2/) | [infer.py](tianyi/models/chenkinnoob_xl_v0_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5125 |
| [ChenkinNoob XL V0.5 (M000345)](tianyi/models/chenkinnoob_xl_v0_5/) | [infer.py](tianyi/models/chenkinnoob_xl_v0_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.45625 |
| [Edit-R1 Qwen Image Edit 2509 (M000346)](tianyi/models/edit_r1_qwen_2509/) | [infer.py](tianyi/models/edit_r1_qwen_2509/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [Kontext HiRes (M000347)](tianyi/models/kontext_hires/) | [infer.py](tianyi/models/kontext_hires/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.592 |
| [HunyuanVideo T2V Q4_K_M (M000360)](tianyi/models/hunyuan_video_t2v_q4_k_m/) | [infer.py](tianyi/models/hunyuan_video_t2v_q4_k_m/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.618840 |
| [HunyuanVideo I2V Q4_1 (M000361)](tianyi/models/hunyuan_video_i2v_q4_1/) | [infer.py](tianyi/models/hunyuan_video_i2v_q4_1/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.782263 |
| [LTXV 0.9.5 Q3_K_S (M000362)](tianyi/models/ltxv_095_q3_k_s/) | [infer.py](tianyi/models/ltxv_095_q3_k_s/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.821534 |
| [LTXV 0.9.6 Distilled Q4_K_M (M000363)](tianyi/models/ltxv_096_distilled_q4_k_m/) | [infer.py](tianyi/models/ltxv_096_distilled_q4_k_m/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.869409 |
| [LTXV 0.9 Q4_K_M (M000364)](tianyi/models/ltxv_09_q4_k_m/) | [infer.py](tianyi/models/ltxv_09_q4_k_m/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.795413 |
| [Wan2.1 FLF2V 720p Q3_K_S (M000369)](tianyi/models/wan21_flf2v_q3_k_s/) | [infer.py](tianyi/models/wan21_flf2v_q3_k_s/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.759646 |
| [Wan2.1 I2V 480p Q4_K_M (M000372)](tianyi/models/wan21_i2v_480p_q4_k_m/) | [infer.py](tianyi/models/wan21_i2v_480p_q4_k_m/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.778129 |
| [Wan2.1 I2V 720p Q3_K_S (M000373)](tianyi/models/wan21_i2v_720p_q3_k_s/) | [infer.py](tianyi/models/wan21_i2v_720p_q3_k_s/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.833193 |
| [Anything v4.5 (M000376)](tianyi/models/anything_v4_5/) | [infer.py](tianyi/models/anything_v4_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [Photorealistic Fuen v1 (M000377)](tianyi/models/photorealistic_fuen_v1/) | [infer.py](tianyi/models/photorealistic_fuen_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [HLL-5b (M000378)](tianyi/models/hll_5b/) | [infer.py](tianyi/models/hll_5b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [Vectorartz Diffusion (M000382)](tianyi/models/vectorartz_diffusion/) | [infer.py](tianyi/models/vectorartz_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [Monetico (M000383)](tianyi/models/monetico/) | [infer.py](tianyi/models/monetico/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [IterComp (M000389)](tianyi/models/itercomp/) | [infer.py](tianyi/models/itercomp/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [CommonCanvas XL-C (M000391)](tianyi/models/common_canvas_xl_c/) | [infer.py](tianyi/models/common_canvas_xl_c/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [CompVis LDM Text-to-Image Large 256 (M000393)](tianyi/models/ldm_text2im_large_256/) | [infer.py](tianyi/models/ldm_text2im_large_256/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5625 |
| [Stable Diffusion v1.4 Original (M000394)](tianyi/models/sd_v1_4_original/) | [infer.py](tianyi/models/sd_v1_4_original/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [Stable Diffusion v1.1 (M000395)](tianyi/models/stable_diffusion_v1_1/) | [infer.py](tianyi/models/stable_diffusion_v1_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Stable Diffusion v1.2 (M000396)](tianyi/models/stable_diffusion_v1_2/) | [infer.py](tianyi/models/stable_diffusion_v1_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Stable Diffusion v1.3 (M000397)](tianyi/models/stable_diffusion_v1_3/) | [infer.py](tianyi/models/stable_diffusion_v1_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [Stable Diffusion v1.4 (M000398)](tianyi/models/stable_diffusion_v1_4/) | [infer.py](tianyi/models/stable_diffusion_v1_4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Complex Lineart (M000404)](tianyi/models/complex_lineart/) | [infer.py](tianyi/models/complex_lineart/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.375000 |
| [seek.art MEGA (M000411)](tianyi/models/seek_art_mega/) | [infer.py](tianyi/models/seek_art_mega/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [SketchStyle (M000416)](tianyi/models/sketchstyle_cutesexyrobutts/) | [infer.py](tianyi/models/sketchstyle_cutesexyrobutts/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.425 |
| [BPModel (M000418)](tianyi/models/bp_model/) | [infer.py](tianyi/models/bp_model/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.525 |
| [Arcane Jinx LTX 2.3 (M000420)](tianyi/models/arcane_jinx_ltx/) | [infer.py](tianyi/models/arcane_jinx_ltx/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.626386 |
| [LTXV Arcane Style (M000422)](tianyi/models/ltxv_arcane_style/) | [infer.py](tianyi/models/ltxv_arcane_style/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.545716 |
| [CyberRealistic Pony (M000431)](tianyi/models/cyberrealistic_pony/) | [infer.py](tianyi/models/cyberrealistic_pony/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [CyberRealistic XL (M000432)](tianyi/models/cyberrealistic_xl/) | [infer.py](tianyi/models/cyberrealistic_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [Cats Musical Diffusion (M000437)](tianyi/models/cats_musical_diffusion/) | [infer.py](tianyi/models/cats_musical_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.58125 |
| [JWST Deep Space Diffusion (M000438)](tianyi/models/jwst_deep_space_diffusion/) | [infer.py](tianyi/models/jwst_deep_space_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.693750 |
| [Tron Legacy Diffusion (M000439)](tianyi/models/tron_legacy_diffusion/) | [infer.py](tianyi/models/tron_legacy_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6 |
| [Van Gogh Diffusion (M000440)](tianyi/models/van_gogh_diffusion/) | [infer.py](tianyi/models/van_gogh_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [DAMO Text-to-Video 1.7B (M000442)](tianyi/models/damo_text_to_video/) | [infer.py](tianyi/models/damo_text_to_video/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.405790 |
| [Protogen Infinity (M000445)](tianyi/models/protogen_infinity/) | [infer.py](tianyi/models/protogen_infinity/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [Protogen Nova (M000446)](tianyi/models/protogen_nova/) | [infer.py](tianyi/models/protogen_nova/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7562500000000001 |
| [Protogen v2.2 (M000447)](tianyi/models/protogen_v2_2/) | [infer.py](tianyi/models/protogen_v2_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Protogen x3.4 (M000448)](tianyi/models/protogen_x3_4/) | [infer.py](tianyi/models/protogen_x3_4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8187500000000001 |
| [Protogen x5.3 (M000449)](tianyi/models/protogen_x5_3/) | [infer.py](tianyi/models/protogen_x5_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Protogen x5.8 (M000450)](tianyi/models/protogen_x5_8/) | [infer.py](tianyi/models/protogen_x5_8/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [FLUX Synthetic Anime (M000454)](tianyi/models/flux_synthetic_anime/) | [infer.py](tianyi/models/flux_synthetic_anime/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.81875 |
| [OpenDalle (M000456)](tianyi/models/opendalle/) | [infer.py](tianyi/models/opendalle/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [OpenDalle v1.1 (M000457)](tianyi/models/open_dalle_v1_1/) | [infer.py](tianyi/models/open_dalle_v1_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [PixArt-Sigma 900M (M000458)](tianyi/models/pixart_sigma_900m/) | [infer.py](tianyi/models/pixart_sigma_900m/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [Proteus RunDiffusion (M000459)](tianyi/models/proteus_rundiffusion/) | [infer.py](tianyi/models/proteus_rundiffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6937500000000001 |
| [Proteus V0.1 (M000460)](tianyi/models/proteus_v0_1/) | [infer.py](tianyi/models/proteus_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9 |
| [Proteus v0.2 (M000461)](tianyi/models/proteus_v0_2/) | [infer.py](tianyi/models/proteus_v0_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.925 |
| [Proteus v0.3 (M000462)](tianyi/models/proteus_v0_3/) | [infer.py](tianyi/models/proteus_v0_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.825 |
| [Proteus v0.4 (M000463)](tianyi/models/proteus_v0_4/) | [infer.py](tianyi/models/proteus_v0_4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Tempest v0.1 (M000464)](tianyi/models/tempest_v0_1/) | [infer.py](tianyi/models/tempest_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8374999999999999 |
| [Shou Xin (M000465)](tianyi/models/shou_xin/) | [infer.py](tianyi/models/shou_xin/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.84375 |
| [Half Illustration (M000466)](tianyi/models/half_illustration/) | [infer.py](tianyi/models/half_illustration/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8812500000000001 |
| [Uncanny Valley (M000467)](tianyi/models/uncanny_valley/) | [infer.py](tianyi/models/uncanny_valley/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [El Dorado (M000468)](tianyi/models/el_dorado/) | [infer.py](tianyi/models/el_dorado/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [El Zipang (M000469)](tianyi/models/el_zipang/) | [infer.py](tianyi/models/el_zipang/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [Zipatrious XL v1.0b (M000470)](tianyi/models/zipatrious_xl_v1_0b/) | [infer.py](tianyi/models/zipatrious_xl_v1_0b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [DeciDiffusion v1.0 (M000474)](tianyi/models/deci_diffusion_v1/) | [infer.py](tianyi/models/deci_diffusion_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.65 |
| [Haru no Sumi (M000484)](tianyi/models/haru_no_sumi/) | [infer.py](tianyi/models/haru_no_sumi/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.06250 |
| [Dreamer SDXL ControlNet Inpaint (M000488)](tianyi/models/dreamer_sdxl_controlnet_inpaint/) | [infer.py](tianyi/models/dreamer_sdxl_controlnet_inpaint/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.51 |
| [FLUX.2 Klein Blueprint Wireframe (M000489)](tianyi/models/klein_blueprint_wireframe/) | [infer.py](tianyi/models/klein_blueprint_wireframe/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.81 |
| [Cyberpunk Anime Diffusion (M000494)](tianyi/models/cyberpunk_anime_diffusion/) | [infer.py](tianyi/models/cyberpunk_anime_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [DGSpitzer Art Diffusion (M000495)](tianyi/models/dgspitzer_art_diffusion/) | [infer.py](tianyi/models/dgspitzer_art_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.58125 |
| [diffusers/ddpm-cifar10-32-demo (M000501)](tianyi/models/ddpm_cifar10_demo/) | [infer.py](tianyi/models/ddpm_cifar10_demo/infer.py) | [evaluate.py · CIFAR-10 Clean-FID](evaluation/clean_fid/evaluate.py) | 158.203893460236 |
| [SDXL InstructPix2Pix 768 (M000504)](tianyi/models/sdxl_instructpix2pix_768/) | [infer.py](tianyi/models/sdxl_instructpix2pix_768/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.526 |
| [SDXL 1.0 Inpainting 0.1 (M000505)](tianyi/models/sdxl_inpainting_0_1/) | [infer.py](tianyi/models/sdxl_inpainting_0_1/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.452 |
| [AbsoluteReality v1.8.1 (M000508)](tianyi/models/absolute_reality_v1_8_1/) | [infer.py](tianyi/models/absolute_reality_v1_8_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [majicMIX realistic v6 (M000509)](tianyi/models/majicmix_realistic_v6/) | [infer.py](tianyi/models/majicmix_realistic_v6/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Photon v1 (M000510)](tianyi/models/photon_v1/) | [infer.py](tianyi/models/photon_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [Texture Synthesis SDXL LoRA (M000518)](tianyi/models/texture_synthesis_sdxl_lora/) | [infer.py](tianyi/models/texture_synthesis_sdxl_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.35625 |
| [Fluffy Kontext LoRA (M000520)](tianyi/models/fluffy_kontext_lora/) | [infer.py](tianyi/models/fluffy_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.65 |
| [Glass Prism Kontext LoRA (M000523)](tianyi/models/glass_prism_kontext_lora/) | [infer.py](tianyi/models/glass_prism_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.466 |
| [Texture Diffusion (M000529)](tianyi/models/texture_diffusion/) | [infer.py](tianyi/models/texture_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.562500 |
| [Dreamlike Anime 1.0 (M000530)](tianyi/models/dreamlike_anime_1_0/) | [infer.py](tianyi/models/dreamlike_anime_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [Dreamlike Diffusion 1.0 (M000531)](tianyi/models/dreamlike_diffusion_1_0/) | [infer.py](tianyi/models/dreamlike_diffusion_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [Dreamlike Photoreal 1.0 (M000532)](tianyi/models/dreamlike_photoreal_1_0/) | [infer.py](tianyi/models/dreamlike_photoreal_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5375 |
| [Dreamlike Photoreal 2.0 (M000533)](tianyi/models/dreamlike_photoreal_2_0/) | [infer.py](tianyi/models/dreamlike_photoreal_2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.63125 |
| [Dahi Puri (M000537)](tianyi/models/dahi_puri/) | [infer.py](tianyi/models/dahi_puri/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.643750 |
| [DucHaiten AIart (M000538)](tianyi/models/duchaiten_aiart/) | [infer.py](tianyi/models/duchaiten_aiart/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [FLUX.2 Klein 9B Consistency LoRA (M000543)](tianyi/models/klein_9b_consistency_lora/) | [infer.py](tianyi/models/klein_9b_consistency_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.772 |
| [FLUX.2 Klein Base 9B Enhanced Details LoRA (M000544)](tianyi/models/klein_base_9b_enhanced_details_lora/) | [infer.py](tianyi/models/klein_base_9b_enhanced_details_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.578 |
| [FLUX.2 Klein 9B Migration LoRA (M000545)](tianyi/models/klein_9b_migration_lora/) | [infer.py](tianyi/models/klein_9b_migration_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.754 |
| [Qwen Edit 2509 Multiple Angles (M000548)](tianyi/models/qwen_edit_multiple_angles/) | [infer.py](tianyi/models/qwen_edit_multiple_angles/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.702 |
| [dx8152 Qwen-Image-Edit-2509-Fusion (M000550)](tianyi/models/qwen_image_edit_2509_fusion/) | [infer.py](tianyi/models/qwen_image_edit_2509_fusion/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.734 |
| [Qwen Image Edit 2509 Light Restoration (M000551)](tianyi/models/qwen_edit_light_restoration/) | [infer.py](tianyi/models/qwen_edit_light_restoration/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.682 |
| [Qwen Image Edit 2509 Relight (M000552)](tianyi/models/qwen_edit_relight/) | [infer.py](tianyi/models/qwen_edit_relight/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.744 |
| [Qwen White Film to Material (M000553)](tianyi/models/qwen_white_film_to_material/) | [infer.py](tianyi/models/qwen_white_film_to_material/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.754 |
| [Qwen Image Edit 2509 White to Scene (M000554)](tianyi/models/qwen_edit_white_to_scene/) | [infer.py](tianyi/models/qwen_edit_white_to_scene/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.726 |
| [SANA-Video 2B 480p (M000567)](tianyi/models/sana_video_2b_480p/) | [infer.py](tianyi/models/sana_video_2b_480p/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.755928 |
| [SANA-Video 2B 720p (M000569)](tianyi/models/sana_video_2b_720p/) | [infer.py](tianyi/models/sana_video_2b_720p/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.6789802014078797 |
| [SANA-Sprint 0.6B Teacher (M000573)](tianyi/models/sana_sprint_0_6b_teacher/) | [infer.py](tianyi/models/sana_sprint_0_6b_teacher/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.925000 |
| [DALL-E 3 XL v2 LoRA (M000575)](tianyi/models/dalle_3_xl_v2/) | [infer.py](tianyi/models/dalle_3_xl_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.84375 |
| [EimisAnimeDiffusion img2img (M000576)](tianyi/models/eimis_anime_diffusion_img2img/) | [infer.py](tianyi/models/eimis_anime_diffusion_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.488 |
| [EimisSemiRealistic v1.0 (M000577)](tianyi/models/eimis_semi_realistic/) | [infer.py](tianyi/models/eimis_semi_realistic/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [Ekmix Diffusion (M000578)](tianyi/models/ekmix_diffusion/) | [infer.py](tianyi/models/ekmix_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [AnyLORA (M000581)](tianyi/models/anylora/) | [infer.py](tianyi/models/anylora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.743750 |
| [ChilloutMix (M000582)](tianyi/models/chilloutmix/) | [infer.py](tianyi/models/chilloutmix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.768750 |
| [epiCRealism (M000583)](tianyi/models/epic_realism/) | [infer.py](tianyi/models/epic_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Inkpunk Diffusion (M000586)](tianyi/models/inkpunk_diffusion/) | [infer.py](tianyi/models/inkpunk_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [KOALA 700M (M000591)](tianyi/models/koala_700m/) | [infer.py](tianyi/models/koala_700m/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.325 |
| [ArtiWaifu Diffusion 1.0 (M000592)](tianyi/models/artiwaifu_diffusion_1_0/) | [infer.py](tianyi/models/artiwaifu_diffusion_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Isometric Game Assets Kontext LoRA (M000619)](tianyi/models/isometric_game_assets_kontext_lora/) | [infer.py](tianyi/models/isometric_game_assets_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.486 |
| [AuraFlow (M000620)](tianyi/models/aura_flow/) | [infer.py](tianyi/models/aura_flow/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [AuraFlow v0.2 (M000621)](tianyi/models/aura_flow_v0_2/) | [infer.py](tianyi/models/aura_flow_v0_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.81875 |
| [AuraFlow v0.3 (M000622)](tianyi/models/aura_flow_v0_3/) | [infer.py](tianyi/models/aura_flow_v0_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.79375 |
| [Klein 4B Background Remove LoRA (M000624)](tianyi/models/klein_background_remove_lora/) | [infer.py](tianyi/models/klein_background_remove_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.512 |
| [Klein 4B Object Remove LoRA (M000625)](tianyi/models/klein_object_remove_lora/) | [infer.py](tianyi/models/klein_object_remove_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.748 |
| [Klein 4B Outpaint LoRA (M000626)](tianyi/models/klein_outpaint_lora/) | [infer.py](tianyi/models/klein_outpaint_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.704 |
| [Klein Base 4B Spritesheet LoRA (M000627)](tianyi/models/klein_spritesheet_lora/) | [infer.py](tianyi/models/klein_spritesheet_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.482 |
| [Klein 4B Zoom LoRA (M000628)](tianyi/models/klein_zoom_lora/) | [infer.py](tianyi/models/klein_zoom_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.774 |
| [LTX 2.3 Audio Reactive v2 (M000632)](tianyi/models/fal_ltx_audio_reactive/) | [infer.py](tianyi/models/fal_ltx_audio_reactive/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.779366 |
| [Plushie Kontext LoRA (M000633)](tianyi/models/plushie_kontext_lora/) | [infer.py](tianyi/models/plushie_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.496 |
| [Qwen Edit 2511 Multiple Angles (M000634)](tianyi/models/qwen_edit_2511_multiple_angles/) | [infer.py](tianyi/models/qwen_edit_2511_multiple_angles/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.772 |
| [Realism Detailer Kontext LoRA (M000635)](tianyi/models/realism_detailer_kontext_lora/) | [infer.py](tianyi/models/realism_detailer_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.506 |
| [FLUX.2 Klein Virtual Tryoff (M000636)](tianyi/models/klein_virtual_tryoff/) | [infer.py](tianyi/models/klein_virtual_tryoff/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.774 |
| [Wojak Kontext LoRA (M000637)](tianyi/models/wojak_kontext_lora/) | [infer.py](tianyi/models/wojak_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.59 |
| [YouTube Thumbnails Kontext LoRA (M000638)](tianyi/models/youtube_thumbnails_kontext_lora/) | [infer.py](tianyi/models/youtube_thumbnails_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.572 |
| [FastMochi NF4 (M000646)](tianyi/models/fastmochi_nf4/) | [infer.py](tianyi/models/fastmochi_nf4/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.597691 |
| [FFusion XL DreamShaper LoRA (M000653)](tianyi/models/ffusion_xl_dreamshaper_lora/) | [infer.py](tianyi/models/ffusion_xl_dreamshaper_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [FFusionXL BASE (M000654)](tianyi/models/ffusion_xl_base/) | [infer.py](tianyi/models/ffusion_xl_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.893750 |
| [ffxxxx/sd-class-butterflies-32 (M000655)](tianyi/models/ffxxxx_butterflies_32/) | [infer.py](tianyi/models/ffxxxx_butterflies_32/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 336.8129052119012 |
| [El Risitas (M000656)](tianyi/models/el_risitas/) | [infer.py](tianyi/models/el_risitas/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55625 |
| [Balloon Art Diffusion (M000657)](tianyi/models/balloon_art_diffusion/) | [infer.py](tianyi/models/balloon_art_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [Microscopic Diffusion (M000658)](tianyi/models/microscopic_diffusion/) | [infer.py](tianyi/models/microscopic_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.49375 |
| [Paper Cut Diffusion (M000659)](tianyi/models/paper_cut_diffusion/) | [infer.py](tianyi/models/paper_cut_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Voxel Art Diffusion (M000660)](tianyi/models/voxel_art_diffusion/) | [infer.py](tianyi/models/voxel_art_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [FireRed Image Edit 1.0 (M000665)](tianyi/models/firered_image_edit_1/) | [infer.py](tianyi/models/firered_image_edit_1/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.674 |
| [Fluently XL Final (M000670)](tianyi/models/fluently_xl_final/) | [infer.py](tianyi/models/fluently_xl_final/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [Fluently XL v4 (M000672)](tianyi/models/fluently_xl_v4/) | [infer.py](tianyi/models/fluently_xl_v4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.825 |
| [FlyMyAI Qwen Edit 2509 InScene (M000674)](tianyi/models/qwen_edit_inscene_2509/) | [infer.py](tianyi/models/qwen_edit_inscene_2509/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.752 |
| [FlyMyAI Qwen Edit InScene (M000675)](tianyi/models/qwen_edit_inscene/) | [infer.py](tianyi/models/qwen_edit_inscene/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.77 |
| [FLUX 80s Cyberpunk LoRA (M000677)](tianyi/models/fofr_flux_80s_cyberpunk/) | [infer.py](tianyi/models/fofr_flux_80s_cyberpunk/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.79375 |
| [FLUX Handwriting LoRA (M000678)](tianyi/models/fofr_flux_handwriting/) | [infer.py](tianyi/models/fofr_flux_handwriting/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.96875 |
| [Kontext JPEG Compression Fix (M000679)](tianyi/models/kontext_jpeg_compression_fix/) | [infer.py](tianyi/models/kontext_jpeg_compression_fix/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.644 |
| [Kontext Make Person Real (M000680)](tianyi/models/kontext_make_person_real/) | [infer.py](tianyi/models/kontext_make_person_real/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.698 |
| [FrankCCCCC/cfm-cifar10-32 (M000691)](tianyi/models/cfm_cifar10_32/) | [infer.py](tianyi/models/cfm_cifar10_32/infer.py) | [evaluate.py · CIFAR-10 Clean-FID](evaluation/clean_fid/evaluate.py) | 163.73532366429407 |
| [Paint Journey v2 (M000693)](tianyi/models/paint_journey_v2/) | [infer.py](tianyi/models/paint_journey_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [F-Lite (M000695)](tianyi/models/f_lite/) | [infer.py](tianyi/models/f_lite/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [Drawatoon v1 (M000700)](tianyi/models/drawatoon_v1/) | [infer.py](tianyi/models/drawatoon_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55625 |
| [SSD-1B Anime v2 (M000702)](tianyi/models/ssd_1b_anime_v2/) | [infer.py](tianyi/models/ssd_1b_anime_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [Mochi 1 Preview (M000712)](tianyi/models/mochi_1_preview/) | [infer.py](tianyi/models/mochi_1_preview/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.68379 |
| [Color-Canny ControlNet (M000716)](tianyi/models/color_canny_controlnet/) | [infer.py](tianyi/models/color_canny_controlnet/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [FLUX Eric Cat LoRA (M000717)](tianyi/models/flux_eric_cat/) | [infer.py](tianyi/models/flux_eric_cat/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.90625 |
| [FLUX 2D Game Assets LoRA (M000722)](tianyi/models/flux_2d_game_assets/) | [infer.py](tianyi/models/flux_2d_game_assets/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.58125 |
| [FLUX Game Assets v2 LoRA (M000723)](tianyi/models/flux_game_assets_v2/) | [infer.py](tianyi/models/flux_game_assets_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875 |
| [FLUX Seamless Texture LoRA (M000724)](tianyi/models/flux_seamless_texture/) | [infer.py](tianyi/models/flux_seamless_texture/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [FLUX White Background LoRA (M000725)](tianyi/models/flux_white_background/) | [infer.py](tianyi/models/flux_white_background/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Fuse It Kontext LoRA (M000726)](tianyi/models/fuse_it_kontext_lora/) | [infer.py](tianyi/models/fuse_it_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.684 |
| [Light Fix Kontext LoRA (M000728)](tianyi/models/light_fix_kontext_lora/) | [infer.py](tianyi/models/light_fix_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.686 |
| [Sketch to Image Kontext LoRA (M000729)](tianyi/models/sketch_to_image_kontext_lora/) | [infer.py](tianyi/models/sketch_to_image_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.596 |
| [google/ddpm-bedroom-256 (M000734)](tianyi/models/google_ddpm_bedroom/) | [infer.py](tianyi/models/google_ddpm_bedroom/infer.py) | [evaluate.py · LSUN Clean-FID](evaluation/clean_fid/evaluate.py) | 89.36486678358156 |
| [google/ddpm-cat-256 (M000735)](tianyi/models/google_ddpm_cat/) | [infer.py](tianyi/models/google_ddpm_cat/infer.py) | [evaluate.py · iNaturalist cat Clean-FID](evaluation/clean_fid/evaluate.py) | 216.53053151535164 |
| [google/ddpm-celebahq-256 (M000736)](tianyi/models/google_ddpm_celebahq/) | [infer.py](tianyi/models/google_ddpm_celebahq/infer.py) | [evaluate.py · FFHQ Clean-FID](evaluation/clean_fid/evaluate.py) | 168.8603116842819 |
| [google/ddpm-church-256 (M000737)](tianyi/models/google_ddpm_church/) | [infer.py](tianyi/models/google_ddpm_church/infer.py) | [evaluate.py · LSUN Clean-FID](evaluation/clean_fid/evaluate.py) | 80.12943628209024 |
| [google/ddpm-cifar10-32 (M000738)](tianyi/models/google_ddpm_cifar10/) | [infer.py](tianyi/models/google_ddpm_cifar10/infer.py) | [evaluate.py · CIFAR-10 Clean-FID](evaluation/clean_fid/evaluate.py) | 158.203893460236 |
| [google/ddpm-ema-bedroom-256 (M000739)](tianyi/models/google_ddpm_ema_bedroom/) | [infer.py](tianyi/models/google_ddpm_ema_bedroom/infer.py) | [evaluate.py · LSUN Clean-FID](evaluation/clean_fid/evaluate.py) | 75.69138724660303 |
| [google/ddpm-ema-cat-256 (M000740)](tianyi/models/google_ddpm_ema_cat/) | [infer.py](tianyi/models/google_ddpm_ema_cat/infer.py) | [evaluate.py · iNaturalist cat Clean-FID](evaluation/clean_fid/evaluate.py) | 212.06921799366023 |
| [google/ddpm-ema-celebahq-256 (M000741)](tianyi/models/google_ddpm_ema_celebahq/) | [infer.py](tianyi/models/google_ddpm_ema_celebahq/infer.py) | [evaluate.py · FFHQ Clean-FID](evaluation/clean_fid/evaluate.py) | 158.9096873069595 |
| [google/ddpm-ema-church-256 (M000742)](tianyi/models/google_ddpm_ema_church/) | [infer.py](tianyi/models/google_ddpm_ema_church/infer.py) | [evaluate.py · LSUN Clean-FID](evaluation/clean_fid/evaluate.py) | 77.53493867815237 |
| [google/ncsnpp-church-256 (M000753)](tianyi/models/ncsnpp_church/) | [infer.py](tianyi/models/ncsnpp_church/infer.py) | [evaluate.py · LSUN Clean-FID](evaluation/clean_fid/evaluate.py) | 80.00502595298184 |
| [Counterfeit v2.0 (M000762)](tianyi/models/counterfeit_v2_0/) | [infer.py](tianyi/models/counterfeit_v2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [Counterfeit v2.5 (M000763)](tianyi/models/counterfeit_v2_5/) | [infer.py](tianyi/models/counterfeit_v2_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [CounterfeitXL (M000765)](tianyi/models/counterfeit_xl/) | [infer.py](tianyi/models/counterfeit_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [Replicant Test01 (M000766)](tianyi/models/replicant_test01/) | [infer.py](tianyi/models/replicant_test01/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.00625 |
| [Replicant v1.0 (M000767)](tianyi/models/replicant_v1_0/) | [infer.py](tianyi/models/replicant_v1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.06875 |
| [MosaicArt (M000772)](tianyi/models/mosaic_art/) | [infer.py](tianyi/models/mosaic_art/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [AnimateDiff Motion Adapter v1.4 (M000773)](tianyi/models/animatediff_motion_v14/) | [infer.py](tianyi/models/animatediff_motion_v14/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.647012 |
| [AnimateDiff Motion Adapter v1.5 (M000774)](tianyi/models/animatediff_motion_v15/) | [infer.py](tianyi/models/animatediff_motion_v15/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.728362 |
| [AnimateDiff Motion Adapter v1.5-2 (M000775)](tianyi/models/animatediff_motion_v15_2/) | [infer.py](tianyi/models/animatediff_motion_v15_2/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.747763 |
| [AnimateDiff Motion Adapter v1.5-3 (M000776)](tianyi/models/animatediff_motion_v15_3/) | [infer.py](tianyi/models/animatediff_motion_v15_3/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.652487 |
| [AnimateDiff Motion LoRA Pan Left (M000777)](tianyi/models/animatediff_lora_pan_left/) | [infer.py](tianyi/models/animatediff_lora_pan_left/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.373696 |
| [AnimateDiff Motion LoRA Pan Right (M000778)](tianyi/models/animatediff_lora_pan_right/) | [infer.py](tianyi/models/animatediff_lora_pan_right/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.379387 |
| [AnimateDiff Motion LoRA Tilt Down (M000779)](tianyi/models/animatediff_lora_tilt_down/) | [infer.py](tianyi/models/animatediff_lora_tilt_down/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.36321 |
| [AnimateDiff Motion LoRA v1.5.3 (M000780)](tianyi/models/animatediff_lora_v1_5_3/) | [infer.py](tianyi/models/animatediff_lora_v1_5_3/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.701196 |
| [AnimateDiff Motion LoRA Zoom In (M000781)](tianyi/models/animatediff_lora_zoom_in/) | [infer.py](tianyi/models/animatediff_lora_zoom_in/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.358636 |
| [AnimateDiff Motion LoRA Zoom Out (M000782)](tianyi/models/animatediff_lora_zoom_out/) | [infer.py](tianyi/models/animatediff_lora_zoom_out/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.350172 |
| [AnimateDiff SparseCtrl RGB (M000783)](tianyi/models/animatediff_sparsectrl_rgb/) | [infer.py](tianyi/models/animatediff_sparsectrl_rgb/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.760479 |
| [IP-Adapter SD1.5 with Kandinsky text prior (M000788)](tianyi/models/ip_adapter_sd15_text_prior/) | [infer.py](tianyi/models/ip_adapter_sd15_text_prior/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7125 |
| [Artstation Diffusion (M000790)](tianyi/models/artstation_diffusion/) | [infer.py](tianyi/models/artstation_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.50625 |
| [Waifu Diffusion (M000791)](tianyi/models/waifu_diffusion/) | [infer.py](tianyi/models/waifu_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.41250000000000003 |
| [Waifu Diffusion v1.3 (M000792)](tianyi/models/waifu_diffusion_v1_3/) | [infer.py](tianyi/models/waifu_diffusion_v1_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6 |
| [Waifu Diffusion XL Aesthetic 0.9 (M000794)](tianyi/models/waifu_diffusion_xl/) | [infer.py](tianyi/models/waifu_diffusion_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.56875 |
| [Evt V2 (M000798)](tianyi/models/evt_v2/) | [infer.py](tianyi/models/evt_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875000000000001 |
| [Evt V3 (M000799)](tianyi/models/evt_v3/) | [infer.py](tianyi/models/evt_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Evt V4 Preview (M000800)](tianyi/models/evt_v4_preview/) | [infer.py](tianyi/models/evt_v4_preview/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [HassanBlend 1.4 (M000802)](tianyi/models/hassanblend_1_4/) | [infer.py](tianyi/models/hassanblend_1_4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [HassanBlend 1.5.1.2 (M000803)](tianyi/models/hassanblend_1_5_1_2/) | [infer.py](tianyi/models/hassanblend_1_5_1_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [e621 Rising v3 (M000805)](tianyi/models/e621_rising_v3/) | [infer.py](tianyi/models/e621_rising_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.2 |
| [NSFW Uncensored (M000807)](tianyi/models/nsfw_uncensored/) | [infer.py](tianyi/models/nsfw_uncensored/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [DateMix (M000808)](tianyi/models/datemix/) | [infer.py](tianyi/models/datemix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [LonganMix (M000809)](tianyi/models/longan_mix/) | [infer.py](tianyi/models/longan_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5625 |
| [RainierMix (M000810)](tianyi/models/rainier_mix/) | [infer.py](tianyi/models/rainier_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [herooooooooo/sd-class-butterflies-32 (M000811)](tianyi/models/herooooooooo_butterflies_32/) | [infer.py](tianyi/models/herooooooooo_butterflies_32/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 273.3105927740214 |
| [FFXIV Cinematic Style v1.1 (M000812)](tianyi/models/ffxiv_cinematic_style/) | [infer.py](tianyi/models/ffxiv_cinematic_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [LTX 2.3 FP8 Quants (M000821)](tianyi/models/ltx23_quants/) | [infer.py](tianyi/models/ltx23_quants/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.559336 |
| [AOM3 HLL4 Final (M000824)](tianyi/models/aom3_hll4_final/) | [infer.py](tianyi/models/aom3_hll4_final/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55625 |
| [Hongyu12123/sd-class-butterflies-32 (M000825)](tianyi/models/hongyu_butterflies_32/) | [infer.py](tianyi/models/hongyu_butterflies_32/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 340.5316866670014 |
| [AniReal (M000826)](tianyi/models/anireal/) | [infer.py](tianyi/models/anireal/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [Baka Diffusion (M000827)](tianyi/models/baka_diffusion/) | [infer.py](tianyi/models/baka_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [Hotshot SDXL-512 (M000829)](tianyi/models/hotshot_sdxl_512/) | [infer.py](tianyi/models/hotshot_sdxl_512/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [huggan/stylegan_cat256 (M000853)](tianyi/models/huggan_stylegan_cat/) | [infer.py](tianyi/models/huggan_stylegan_cat/infer.py) | [evaluate.py · iNaturalist cat Clean-FID](evaluation/clean_fid/evaluate.py) | 186.21614811881005 |
| [huggingnft/alpacadabraz (M000856)](tianyi/models/huggingnft_alpacadabraz/) | [infer.py](tianyi/models/huggingnft_alpacadabraz/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | FID=158.92400080328525；KID=0.18282401942990417 ± 0.002192915255347567 |
| [huggingnft/azuki (M000857)](tianyi/models/huggingnft_azuki/) | [infer.py](tianyi/models/huggingnft_azuki/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | FID=231.2242702448691；KID=0.2560127638869581 ± 0.0025701272789847704 |
| [huggingnft/boredapeyachtclub (M000858)](tianyi/models/huggingnft_boredapeyachtclub/) | [infer.py](tianyi/models/huggingnft_boredapeyachtclub/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | FID=375.04874621130676；KID=0.5060183855547233 ± 0.003928984477112532 |
| [huggingnft/cryptopunks (M000860)](tianyi/models/huggingnft_cryptopunks/) | [infer.py](tianyi/models/huggingnft_cryptopunks/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 195.034512162535 |
| [huggingnft/cryptoskulls (M000861)](tianyi/models/huggingnft_cryptoskulls/) | [infer.py](tianyi/models/huggingnft_cryptoskulls/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 174.86667518712403 |
| [huggingnft/cyberkongz (M000862)](tianyi/models/huggingnft_cyberkongz/) | [infer.py](tianyi/models/huggingnft_cyberkongz/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 253.3548767992449 |
| [huggingnft/dooggies (M000863)](tianyi/models/huggingnft_dooggies/) | [infer.py](tianyi/models/huggingnft_dooggies/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 248.4357076841672 |
| [huggingnft/etherbears (M000864)](tianyi/models/huggingnft_etherbears/) | [infer.py](tianyi/models/huggingnft_etherbears/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 126.1983881076035 |
| [huggingnft/hapeprime (M000865)](tianyi/models/huggingnft_hapeprime/) | [infer.py](tianyi/models/huggingnft_hapeprime/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 396.5260630937477 |
| [huggingnft/mini-mutants (M000866)](tianyi/models/huggingnft_mini_mutants/) | [infer.py](tianyi/models/huggingnft_mini_mutants/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 141.75258108835712 |
| [huggingnft/nftrex (M000867)](tianyi/models/huggingnft_nftrex/) | [infer.py](tianyi/models/huggingnft_nftrex/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 198.84497831034014 |
| [huggingnft/theshiboshis (M000868)](tianyi/models/huggingnft_theshiboshis/) | [infer.py](tianyi/models/huggingnft_theshiboshis/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 329.873717908637 |
| [huggingnft/trippytoadznft (M000869)](tianyi/models/huggingnft_trippytoadznft/) | [infer.py](tianyi/models/huggingnft_trippytoadznft/infer.py) | [evaluate.py · Nouns FID/KID](evaluation/nouns/evaluate.py) | 323.334523062273 |
| [HunyuanVideo Diffusers (M000871)](tianyi/models/hunyuan_video_diffusers/) | [infer.py](tianyi/models/hunyuan_video_diffusers/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.665729 |
| [Taiyi Stable Diffusion 1B Anime Chinese v0.1 (M000880)](tianyi/models/taiyi_sd_1b_anime_chinese/) | [infer.py](tianyi/models/taiyi_sd_1b_anime_chinese/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.14375 |
| [Taiyi Stable Diffusion 1B Chinese-EN v0.1 (M000881)](tianyi/models/taiyi_sd_1b_chinese_en/) | [infer.py](tianyi/models/taiyi_sd_1b_chinese_en/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.36875 |
| [Taiyi Stable Diffusion 1B Chinese v0.1 (M000882)](tianyi/models/taiyi_sd_1b_chinese/) | [infer.py](tianyi/models/taiyi_sd_1b_chinese/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.26875 |
| [Taiyi Stable Diffusion XL 3.5B (M000883)](tianyi/models/taiyi_sd_xl_3_5b/) | [infer.py](tianyi/models/taiyi_sd_xl_3_5b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.33125000000000004 |
| [SDXS 512 v0.9 (M000886)](tianyi/models/sdxs_512_0_9/) | [infer.py](tianyi/models/sdxs_512_0_9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [Glittering Portrait Kontext (M000891)](tianyi/models/glittering_portrait_kontext_lora/) | [infer.py](tianyi/models/glittering_portrait_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.604 |
| [Overlay Kontext LoRA (M000892)](tianyi/models/overlay_kontext_lora/) | [infer.py](tianyi/models/overlay_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.644 |
| [Instruct Cartoonizer (M000904)](tianyi/models/instruct_cartoonizer/) | [infer.py](tianyi/models/instruct_cartoonizer/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.454 |
| [GTA5 Artwork Diffusion (M000912)](tianyi/models/gta5_artwork_diffusion/) | [infer.py](tianyi/models/gta5_artwork_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Marvel What If Diffusion (M000913)](tianyi/models/marvel_what_if_diffusion/) | [infer.py](tianyi/models/marvel_what_if_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.54375 |
| [SynthwavePunk v2 (M000914)](tianyi/models/synthwave_punk_v2/) | [infer.py](tianyi/models/synthwave_punk_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [Valorant Diffusion (M000915)](tianyi/models/valorant_diffusion/) | [infer.py](tianyi/models/valorant_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.706250 |
| [Grapefruit v3.1 (M000917)](tianyi/models/grapefruit_v3_1/) | [infer.py](tianyi/models/grapefruit_v3_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [FlashSDXL (M000925)](tianyi/models/flash_sdxl/) | [infer.py](tianyi/models/flash_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.00625 |
| [Jasper FLUX ControlNet Depth (M000926)](tianyi/models/jasper_flux_controlnet_depth/) | [infer.py](tianyi/models/jasper_flux_controlnet_depth/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.806250 |
| [JoyAI Image Edit (M000939)](tianyi/models/joyai_image_edit/) | [infer.py](tianyi/models/joyai_image_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.822 |
| [JoyAI Image Edit Plus ComfyUI (M000940)](tianyi/models/joyai_image_edit_plus_comfyui/) | [infer.py](tianyi/models/joyai_image_edit_plus_comfyui/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.734 |
| [Azzy (M000944)](tianyi/models/azzy/) | [infer.py](tianyi/models/azzy/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.650000 |
| [Sammod (M000949)](tianyi/models/sammod/) | [infer.py](tianyi/models/sammod/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [7th Heaven Izumi Abyssdiff (M000950)](tianyi/models/seventh_heaven_izumi_abyssdiff/) | [infer.py](tianyi/models/seventh_heaven_izumi_abyssdiff/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7562500000000001 |
| [Double Exposure Diffusion (M000952)](tianyi/models/double_exposure_diffusion/) | [infer.py](tianyi/models/double_exposure_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Anything Midjourney v4.1 (M000955)](tianyi/models/anything_midjourney_v4_1/) | [infer.py](tianyi/models/anything_midjourney_v4_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [WAI Illustrious v8.0 (M000956)](tianyi/models/wai_illustrious_v80/) | [infer.py](tianyi/models/wai_illustrious_v80/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Epic Diffusion (M000957)](tianyi/models/epic_diffusion/) | [infer.py](tianyi/models/epic_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [Epic Diffusion v1.1 (M000958)](tianyi/models/epic_diffusion_v1_1/) | [infer.py](tianyi/models/epic_diffusion_v1_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [A Certain Model (M000961)](tianyi/models/a_certain_model/) | [infer.py](tianyi/models/a_certain_model/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [A Certain Thing (M000962)](tianyi/models/a_certain_thing/) | [infer.py](tianyi/models/a_certain_thing/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [A Certainty (M000963)](tianyi/models/a_certainty/) | [infer.py](tianyi/models/a_certainty/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.69375 |
| [Qwen Edit 2509 Photous (M000967)](tianyi/models/qwen_edit_2509_photous/) | [infer.py](tianyi/models/qwen_edit_2509_photous/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.76 |
| [Joyfox Qwen Image Edit 2511 Upscale2K (M000969)](tianyi/models/joyfox_qwen_edit_2511_upscale_2k/) | [infer.py](tianyi/models/joyfox_qwen_edit_2511_upscale_2k/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.37 |
| [Joyfox Qwen Meitu (M000970)](tianyi/models/joyfox_qwen_meitu/) | [infer.py](tianyi/models/joyfox_qwen_meitu/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.782 |
| [VOXO (M000977)](tianyi/models/voxo/) | [infer.py](tianyi/models/voxo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.79375 |
| [Pokémon Stable Diffusion (M000980)](tianyi/models/pokemon_stable_diffusion/) | [infer.py](tianyi/models/pokemon_stable_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.11875 |
| [LTX-2 Cakeify (M000981)](tianyi/models/ltx2_cakeify/) | [infer.py](tianyi/models/ltx2_cakeify/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7626499032868579 |
| [LTX-2 Eat (M000982)](tianyi/models/ltx2_eat/) | [infer.py](tianyi/models/ltx2_eat/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.732558 |
| [LTX-2 Hydraulic Press (M000983)](tianyi/models/ltx2_hydraulic_press/) | [infer.py](tianyi/models/ltx2_hydraulic_press/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.840442 |
| [LTX-2 Inflate It (M000984)](tianyi/models/ltx2_inflate/) | [infer.py](tianyi/models/ltx2_inflate/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8003281078862221 |
| [Karlo v1 Alpha (M000986)](tianyi/models/karlo_v1_alpha/) | [infer.py](tianyi/models/karlo_v1_alpha/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [Kandinsky 2.1 image editing (M000987)](tianyi/models/kandinsky_2_1_img2img/) | [infer.py](tianyi/models/kandinsky_2_1_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.45 |
| [Kandinsky 2.2 Composite (M000989)](tianyi/models/kandinsky_2_2_composite/) | [infer.py](tianyi/models/kandinsky_2_2_composite/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Kandinsky 2.2 Prior (M000991)](tianyi/models/kandinsky_2_2_prior/) | [infer.py](tianyi/models/kandinsky_2_2_prior/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [Kandinsky 3 (M000992)](tianyi/models/kandinsky_3/) | [infer.py](tianyi/models/kandinsky_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [Kohaku XL Delta (M001000)](tianyi/models/kohaku_xl_delta/) | [infer.py](tianyi/models/kohaku_xl_delta/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.20625 |
| [Kohaku XL Epsilon (M001001)](tianyi/models/kohaku_xl_epsilon/) | [infer.py](tianyi/models/kohaku_xl_epsilon/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.13125 |
| [Kohbanye Pixel Art Style (M001023)](tianyi/models/kohbanye_pixel_art_style/) | [infer.py](tianyi/models/kohbanye_pixel_art_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.65 |
| [2.5D Toonimies (M001025)](tianyi/models/toonimies_2_5d/) | [infer.py](tianyi/models/toonimies_2_5d/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6000000000000001 |
| [Relighting Kontext LoRA V3 (M001026)](tianyi/models/relighting_kontext_lora_v3/) | [infer.py](tianyi/models/relighting_kontext_lora_v3/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.7 |
| [Ghibli Kontext LoRA (M001027)](tianyi/models/ghibli_kontext_lora/) | [infer.py](tianyi/models/ghibli_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.674 |
| [Krea Aesthetic ControlNet (M001033)](tianyi/models/krea_aesthetic_controlnet/) | [infer.py](tianyi/models/krea_aesthetic_controlnet/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.46875 |
| [Midjourney v6 LoRA (M001045)](tianyi/models/midjourney_v6_lora/) | [infer.py](tianyi/models/midjourney_v6_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [Kolors (M001046)](tianyi/models/kolors/) | [infer.py](tianyi/models/kolors/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6499999999999999 |
| [Kolors image-to-image (M001047)](tianyi/models/kolors_img2img/) | [infer.py](tianyi/models/kolors_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.552 |
| [Kolors Inpainting (M001048)](tianyi/models/kolors_inpainting/) | [infer.py](tianyi/models/kolors_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.502 |
| [DreamBooth Avatar (M001057)](tianyi/models/dreambooth_avatar/) | [infer.py](tianyi/models/dreambooth_avatar/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [Stable Diffusion Naruto (M001059)](tianyi/models/sd_naruto/) | [infer.py](tianyi/models/sd_naruto/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5625 |
| [Stable Diffusion Pokémon (M001060)](tianyi/models/sd_pokemon/) | [infer.py](tianyi/models/sd_pokemon/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.11875 |
| [Guohua Diffusion (M001062)](tianyi/models/guohua_diffusion/) | [infer.py](tianyi/models/guohua_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [LCM LoRA SD 1.5 (M001065)](tianyi/models/lcm_lora_sd15/) | [infer.py](tianyi/models/lcm_lora_sd15/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.506 |
| [LCM LoRA SDXL (M001066)](tianyi/models/lcm_lora_sdxl/) | [infer.py](tianyi/models/lcm_lora_sdxl/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.526 |
| [LCM LoRA SSD-1B (M001067)](tianyi/models/lcm_lora_ssd_1b/) | [infer.py](tianyi/models/lcm_lora_ssd_1b/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.54 |
| [LCM SDXL (M001068)](tianyi/models/lcm_sdxl/) | [infer.py](tianyi/models/lcm_sdxl/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.534 |
| [LCM SSD-1B (M001069)](tianyi/models/lcm_ssd_1b/) | [infer.py](tianyi/models/lcm_ssd_1b/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.578 |
| [SD 1.5 Brightness ControlNet (M001070)](tianyi/models/sd15_brightness_controlnet/) | [infer.py](tianyi/models/sd15_brightness_controlnet/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.418 |
| [NoobAI XL 1.1 (M001072)](tianyi/models/noobai_xl_1_1/) | [infer.py](tianyi/models/noobai_xl_1_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.225 |
| [NoobAI XL V-Pred 1.0 (M001073)](tianyi/models/noobai_xl_vpred_1_0/) | [infer.py](tianyi/models/noobai_xl_vpred_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.00625 |
| [Illustrious XL v1.0 (M001090)](tianyi/models/illustrious_xl_v1_0/) | [infer.py](tianyi/models/illustrious_xl_v1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [MergeStove 2.5D (M001091)](tianyi/models/mergestove_2_5d/) | [infer.py](tianyi/models/mergestove_2_5d/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [LongAnimateDiff (M001092)](tianyi/models/long_animatediff/) | [infer.py](tianyi/models/long_animatediff/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.691704 |
| [LTX-2 19B (M001093)](tianyi/models/ltx_2_19b/) | [infer.py](tianyi/models/ltx_2_19b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.666995 |
| [LTX-2 Camera Control Dolly Left (M001098)](tianyi/models/ltx2_camera_dolly_left/) | [infer.py](tianyi/models/ltx2_camera_dolly_left/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.642156 |
| [LTX-2 Camera Control Dolly Right (M001100)](tianyi/models/ltx2_camera_dolly_right/) | [infer.py](tianyi/models/ltx2_camera_dolly_right/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.677307 |
| [LTX-2 Camera Control Jib Down (M001101)](tianyi/models/ltx2_camera_jib_down/) | [infer.py](tianyi/models/ltx2_camera_jib_down/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.637869 |
| [LTX-2 Camera Control Static (M001102)](tianyi/models/ltx2_camera_static/) | [infer.py](tianyi/models/ltx2_camera_static/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.650268 |
| [LTX 2.3 Image to Video (M001103)](tianyi/models/ltx23_image_to_video/) | [infer.py](tianyi/models/ltx23_image_to_video/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8618371369477693 |
| [LTX-Video 0.9.8 13B Dev (M001112)](tianyi/models/ltx_video_098_13b_dev/) | [infer.py](tianyi/models/ltx_video_098_13b_dev/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.830635 |
| [LTX-Video 0.9.1 (M001113)](tianyi/models/ltx_video_091/) | [infer.py](tianyi/models/ltx_video_091/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.588358 |
| [LTX-Video 0.9.5 (M001114)](tianyi/models/ltx_video_095/) | [infer.py](tianyi/models/ltx_video_095/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.609635 |
| [LTX-Video 0.9.7 Dev (M001115)](tianyi/models/ltx_video_097_dev/) | [infer.py](tianyi/models/ltx_video_097_dev/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.561228 |
| [LTX-Video 0.9.7 Distilled (M001116)](tianyi/models/ltx_video_097_distilled/) | [infer.py](tianyi/models/ltx_video_097_distilled/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.699829 |
| [LTX-Video 0.9.8 13B Distilled (M001117)](tianyi/models/ltx_video_098_13b_distilled/) | [infer.py](tianyi/models/ltx_video_098_13b_distilled/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.868801 |
| [Qwen Image Edit 2511 Lightning 4-step BF16 (M001128)](tianyi/models/qwen_edit_2511_lightning_4step/) | [infer.py](tianyi/models/qwen_edit_2511_lightning_4step/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.798 |
| [Wan2.1 I2V LightX2V Step Distill (M001131)](tianyi/models/wan21_i2v_lightx2v_distill/) | [infer.py](tianyi/models/wan21_i2v_lightx2v_distill/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7833925349071361 |
| [Wan2.1 LongCat step 1000 (M001133)](tianyi/models/wan21_longcat_step1000/) | [infer.py](tianyi/models/wan21_longcat_step1000/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.684474 |
| [Wan2.1 LongCat step 1500 (M001134)](tianyi/models/wan21_longcat_step1500/) | [infer.py](tianyi/models/wan21_longcat_step1500/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.685743 |
| [Wan2.1 LongCat step 500 (M001135)](tianyi/models/wan21_longcat_step500/) | [infer.py](tianyi/models/wan21_longcat_step500/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.685008 |
| [Wan2.1 T2V LightX2V Step Distill (M001138)](tianyi/models/wan21_t2v_lightx2v_distill/) | [infer.py](tianyi/models/wan21_t2v_lightx2v_distill/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.711687 |
| [Wan2.2 I2V A14B MoE Distill LightX2V (M001140)](tianyi/models/wan22_i2v_moe_distill_lightx2v/) | [infer.py](tianyi/models/wan22_i2v_moe_distill_lightx2v/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7533426675799622 |
| [Wan2.2 I2V Seko V1 (M001141)](tianyi/models/wan22_i2v_seko_v1/) | [infer.py](tianyi/models/wan22_i2v_seko_v1/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7921101031160184 |
| [Animagine XL (M001146)](tianyi/models/animagine_xl/) | [infer.py](tianyi/models/animagine_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5625 |
| [Anime Detailer XL LoRA (M001148)](tianyi/models/anime_detailer_xl_lora/) | [infer.py](tianyi/models/anime_detailer_xl_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [Anything v3.1 (M001149)](tianyi/models/anything_v3_1/) | [infer.py](tianyi/models/anything_v3_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [Anything v3.0 (Linaqruf) (M001150)](tianyi/models/linaqruf_anything_v3_0/) | [infer.py](tianyi/models/linaqruf_anything_v3_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [Hitokomoru Diffusion (M001151)](tianyi/models/hitokomoru_diffusion/) | [infer.py](tianyi/models/hitokomoru_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Hitokomoru Diffusion v2 (M001152)](tianyi/models/hitokomoru_diffusion_v2/) | [infer.py](tianyi/models/hitokomoru_diffusion_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.325 |
| [ControlNet SD 1.5 InstructPix2Pix (M001165)](tianyi/models/controlnet_sd15_instructpix2pix/) | [infer.py](tianyi/models/controlnet_sd15_instructpix2pix/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.486 |
| [ControlNet SD1.5 Shuffle (M001166)](tianyi/models/controlnet_sd15_shuffle_coco25/) | [infer.py](tianyi/models/controlnet_sd15_shuffle_coco25/infer.py) | [evaluate.py · COCO25 histogram similarity](evaluation/coco_control/evaluate.py) | 0.9518238095 |
| [ControlNet 1.1 Tile for SD 1.5 (M001167)](tianyi/models/controlnet_sd15_tile/) | [infer.py](tianyi/models/controlnet_sd15_tile/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.532 |
| [ControlNet 1.1 SD 1.5 Depth (M001168)](tianyi/models/controlnet_sd15_depth_coco25/) | [infer.py](tianyi/models/controlnet_sd15_depth_coco25/infer.py) | [evaluate.py · COCO25 depth Spearman](evaluation/coco_control/evaluate.py) | 0.92313572 |
| [ControlNet 1.1 SD 1.5 Canny (M001169)](tianyi/models/controlnet_v11p_sd15_canny/) | [infer.py](tianyi/models/controlnet_v11p_sd15_canny/infer.py) | [evaluate.py · COCO25 Canny F1](evaluation/coco_control/evaluate.py) | 0.7310567554 |
| [ControlNet SD 1.5 Inpaint (M001170)](tianyi/models/controlnet_sd15_inpaint/) | [infer.py](tianyi/models/controlnet_sd15_inpaint/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.45 |
| [lllyasviel/control_v11p_sd15_lineart (M001171)](tianyi/models/controlnet_sd15_lineart_coco25/) | [infer.py](tianyi/models/controlnet_sd15_lineart_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.6335206126 |
| [lllyasviel/control_v11p_sd15_mlsd (M001172)](tianyi/models/controlnet_sd15_mlsd_coco25/) | [infer.py](tianyi/models/controlnet_sd15_mlsd_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.4429708594 |
| [ControlNet 1.1 SD 1.5 NormalBae (M001173)](tianyi/models/controlnet_sd15_normalbae_coco25/) | [infer.py](tianyi/models/controlnet_sd15_normalbae_coco25/infer.py) | [evaluate.py · COCO25 normal cosine](evaluation/coco_control/evaluate.py) | 0.89566037 |
| [ControlNet 1.1 SD 1.5 OpenPose (M001174)](tianyi/models/controlnet_sd15_openpose_coco25/) | [infer.py](tianyi/models/controlnet_sd15_openpose_coco25/infer.py) | [evaluate.py · COCO25 caption R-Precision@1](evaluation/coco_control/evaluate.py) | 0.96 |
| [lllyasviel/control_v11p_sd15_scribble (M001175)](tianyi/models/controlnet_sd15_scribble_coco25/) | [infer.py](tianyi/models/controlnet_sd15_scribble_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.625420328 |
| [ControlNet 1.1 SD 1.5 Segmentation (M001176)](tianyi/models/controlnet_sd15_seg_coco25/) | [infer.py](tianyi/models/controlnet_sd15_seg_coco25/infer.py) | [evaluate.py · COCO25 segmentation mIoU](evaluation/coco_control/evaluate.py) | 0.119340811 |
| [lllyasviel/control_v11p_sd15_softedge (M001177)](tianyi/models/controlnet_sd15_softedge_coco25/) | [infer.py](tianyi/models/controlnet_sd15_softedge_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.8586420434 |
| [ControlNet 1.1 Anime Lineart (M001178)](tianyi/models/controlnet_sd15_lineart_anime_toonout25/) | [infer.py](tianyi/models/controlnet_sd15_lineart_anime_toonout25/infer.py) | [evaluate.py · ToonOut25 line F1](evaluation/coco_control/evaluate.py) | 0.7519318204 |
| [SD ControlNet Canny (M001180)](tianyi/models/sd_controlnet_canny_coco25/) | [infer.py](tianyi/models/sd_controlnet_canny_coco25/infer.py) | [evaluate.py · COCO25 Canny F1](evaluation/coco_control/evaluate.py) | 0.72784210 |
| [SD ControlNet Depth (M001181)](tianyi/models/sd_controlnet_depth_coco25/) | [infer.py](tianyi/models/sd_controlnet_depth_coco25/infer.py) | [evaluate.py · COCO25 depth Spearman](evaluation/coco_control/evaluate.py) | 0.91896607 |
| [lllyasviel/sd-controlnet-hed (M001182)](tianyi/models/sd_controlnet_hed_coco25/) | [infer.py](tianyi/models/sd_controlnet_hed_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.780224457 |
| [lllyasviel/sd-controlnet-mlsd (M001183)](tianyi/models/sd_controlnet_mlsd_coco25/) | [infer.py](tianyi/models/sd_controlnet_mlsd_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.4184342436 |
| [SD ControlNet Normal (M001184)](tianyi/models/sd_controlnet_normal_coco25/) | [infer.py](tianyi/models/sd_controlnet_normal_coco25/infer.py) | [evaluate.py · COCO25 normal cosine](evaluation/coco_control/evaluate.py) | 0.8078695428 |
| [SD ControlNet OpenPose (M001185)](tianyi/models/sd_controlnet_openpose_coco25/) | [infer.py](tianyi/models/sd_controlnet_openpose_coco25/infer.py) | [evaluate.py · COCO25 caption R-Precision@1](evaluation/coco_control/evaluate.py) | 0.92 |
| [lllyasviel/sd-controlnet-scribble (M001186)](tianyi/models/sd_controlnet_scribble_coco25/) | [infer.py](tianyi/models/sd_controlnet_scribble_coco25/infer.py) | [evaluate.py · COCO25 edge F1](evaluation/coco_control/evaluate.py) | 0.6574764511 |
| [SD ControlNet Segmentation (M001187)](tianyi/models/sd_controlnet_seg_coco25/) | [infer.py](tianyi/models/sd_controlnet_seg_coco25/infer.py) | [evaluate.py · COCO25 segmentation mIoU](evaluation/coco_control/evaluate.py) | 0.100116136 |
| [moeFussion v3.0.0 (M001195)](tianyi/models/moefussion_v3/) | [infer.py](tianyi/models/moefussion_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8875 |
| [LTX 2.3 CRT Animation (M001199)](tianyi/models/ltx23_crt_animation/) | [infer.py](tianyi/models/ltx23_crt_animation/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.514528 |
| [FLUX.2 Multi-Angles LoRA v2 (M001200)](tianyi/models/flux2_multi_angles_v2/) | [infer.py](tianyi/models/flux2_multi_angles_v2/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.76 |
| [Qwen Edit 2509 Next Scene (M001202)](tianyi/models/qwen_edit_next_scene/) | [infer.py](tianyi/models/qwen_edit_next_scene/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.71 |
| [Qwen Edit 2511 Anything2Real (M001203)](tianyi/models/qwen_edit_anything2real/) | [infer.py](tianyi/models/qwen_edit_anything2real/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.726 |
| [Qwen Edit Anything2Real Alpha (M001204)](tianyi/models/qwen_edit_anything_to_real/) | [infer.py](tianyi/models/qwen_edit_anything_to_real/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.682 |
| [FuzzyHazel (M001207)](tianyi/models/fuzzyhazel/) | [infer.py](tianyi/models/fuzzyhazel/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6187499999999999 |
| [Furry Diffusion (M001213)](tianyi/models/furry_diffusion/) | [infer.py](tianyi/models/furry_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.29375 |
| [AbsoluteReality (M001217)](tianyi/models/absolute_reality/) | [infer.py](tianyi/models/absolute_reality/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [DreamShaper 8 (ComfyUI) (M001219)](tianyi/models/dreamshaper_8_comfy/) | [infer.py](tianyi/models/dreamshaper_8_comfy/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.84375 |
| [DreamShaper 7 (M001220)](tianyi/models/dreamshaper_7/) | [infer.py](tianyi/models/dreamshaper_7/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.825 |
| [DreamShaper 8 (M001221)](tianyi/models/dreamshaper_8/) | [infer.py](tianyi/models/dreamshaper_8/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [DreamShaper 8 Inpainting (M001222)](tianyi/models/dreamshaper_8_inpainting/) | [infer.py](tianyi/models/dreamshaper_8_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.45 |
| [DreamShaper XL 1.0 (M001223)](tianyi/models/dreamshaper_xl_1_0/) | [infer.py](tianyi/models/dreamshaper_xl_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.54375 |
| [DreamShaper XL v2 Turbo (M001226)](tianyi/models/dreamshaper_xl_v2_turbo/) | [infer.py](tianyi/models/dreamshaper_xl_v2_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [NeverEnding Dream 1.22 (M001227)](tianyi/models/never_ending_dream_1_22/) | [infer.py](tianyi/models/never_ending_dream_1_22/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [Pony Diffusion V6 XL (M001228)](tianyi/models/pony_diffusion_v6_xl/) | [infer.py](tianyi/models/pony_diffusion_v6_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.49375 |
| [CharHelper (M001234)](tianyi/models/charhelper/) | [infer.py](tianyi/models/charhelper/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.312500 |
| [Mann-E Dreams (M001235)](tianyi/models/mann_e_dreams/) | [infer.py](tianyi/models/mann_e_dreams/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [Manojb Stable Diffusion 2.1 Base (M001236)](tianyi/models/manojb_sd21_base/) | [infer.py](tianyi/models/manojb_sd21_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.725 |
| [InstructIR (M001239)](tianyi/models/instructir/) | [infer.py](tianyi/models/instructir/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.434 |
| [MeinaMix V10 (M001250)](tianyi/models/meina_mix_v10/) | [infer.py](tianyi/models/meina_mix_v10/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [MeinaMix v11 (M001251)](tianyi/models/meina_mix_v11/) | [infer.py](tianyi/models/meina_mix_v11/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [Meissonic (M001252)](tianyi/models/meissonic/) | [infer.py](tianyi/models/meissonic/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.48124999999999996 |
| [LongCat-Image (M001253)](tianyi/models/longcat_image/) | [infer.py](tianyi/models/longcat_image/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.95 |
| [LongCat-Image-Dev (M001254)](tianyi/models/longcat_image_dev/) | [infer.py](tianyi/models/longcat_image_dev/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.925 |
| [MagicalMix v2 (M001258)](tianyi/models/magical_mix_v2/) | [infer.py](tianyi/models/magical_mix_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6937500000000001 |
| [Diffusion-DPO SD1.5 (M001263)](tianyi/models/dpo_sd15_text2image_v1/) | [infer.py](tianyi/models/dpo_sd15_text2image_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [Diffusion-DPO SDXL (M001264)](tianyi/models/dpo_sdxl_text2image_v1/) | [infer.py](tianyi/models/dpo_sdxl_text2image_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [Midu Chinese Style Stable Diffusion 2 v0.1 (M001271)](tianyi/models/chinese_style_sd2_v0_1/) | [infer.py](tianyi/models/chinese_style_sd2_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.2875 |
| [SDXL Wrong LoRA (M001274)](tianyi/models/sdxl_wrong_lora/) | [infer.py](tianyi/models/sdxl_wrong_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [Lowpoly World (M001277)](tianyi/models/lowpoly_world/) | [infer.py](tianyi/models/lowpoly_world/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Mitsua Diffusion CC0 (M001284)](tianyi/models/mitsua_diffusion_cc0/) | [infer.py](tianyi/models/mitsua_diffusion_cc0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.40625 |
| [Mitsua Diffusion One (M001285)](tianyi/models/mitsua_diffusion_one/) | [infer.py](tianyi/models/mitsua_diffusion_one/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.41875 |
| [Model Hub Stable Video Diffusion XT (M001294)](tianyi/models/model_hub_svd_xt/) | [infer.py](tianyi/models/model_hub_svd_xt/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8238522814223348 |
| [Diffusion Fashion (M001295)](tianyi/models/diffusion_fashion/) | [infer.py](tianyi/models/diffusion_fashion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [LTX 2.3 Multi-Reference Character Storyboard (M001302)](tianyi/models/ltx23_character_storyboard/) | [infer.py](tianyi/models/ltx23_character_storyboard/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7871295060906514 |
| [FLUX Tarot v1 LoRA (M001304)](tianyi/models/multimodalart_flux_tarot/) | [infer.py](tianyi/models/multimodalart_flux_tarot/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.96875 |
| [SDXL Perturbed Attention Guidance (M001307)](tianyi/models/sdxl_perturbed_attention_guidance/) | [infer.py](tianyi/models/sdxl_perturbed_attention_guidance/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [FLUX Vintage Ads LoRA (M001308)](tianyi/models/multimodalart_flux_vintage_ads/) | [infer.py](tianyi/models/multimodalart_flux_vintage_ads/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9624999999999999 |
| [MyneFactory Base (M001310)](tianyi/models/mf_base/) | [infer.py](tianyi/models/mf_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [TrinArt Characters 19.2M (M001312)](tianyi/models/trinart_characters/) | [infer.py](tianyi/models/trinart_characters/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.63125 |
| [Trinart Stable Diffusion v2 (M001315)](tianyi/models/trinart_stable_diffusion_v2/) | [infer.py](tianyi/models/trinart_stable_diffusion_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [FLUX Animation2K LoRA (M001325)](tianyi/models/nerijs_flux_animation2k/) | [infer.py](tianyi/models/nerijs_flux_animation2k/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.93125 |
| [FLUX Dark Fantasy Illustration v2 LoRA (M001326)](tianyi/models/nerijs_flux_dark_fantasy/) | [infer.py](tianyi/models/nerijs_flux_dark_fantasy/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9125 |
| [nhathoangfoto Flux.2-Klein-9B-Mannequin (M001336)](tianyi/models/flux2_klein_9b_mannequin/) | [infer.py](tianyi/models/flux2_klein_9b_mannequin/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.8 |
| [Stable Diffusion Logo Fine-Tune (M001342)](tianyi/models/logo_finetune/) | [infer.py](tianyi/models/logo_finetune/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [Nilaier Waifu Diffusers (M001343)](tianyi/models/nilaier_waifu_diffusers/) | [infer.py](tianyi/models/nilaier_waifu_diffusers/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.631250 |
| [nileshsy/sd-class-butterflies-64_new (M001344)](tianyi/models/nileshsy_butterflies_64/) | [infer.py](tianyi/models/nileshsy_butterflies_64/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 204.99037037121525 |
| [CogVideoX1.5 Prompt Camera Motion (M001346)](tianyi/models/cogvideox_camera_motion/) | [infer.py](tianyi/models/cogvideox_camera_motion/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.781673 |
| [Mochi 1 Transformer 42 (M001347)](tianyi/models/mochi_1_transformer_42/) | [infer.py](tianyi/models/mochi_1_transformer_42/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.600936 |
| [Arcane Diffusion (M001350)](tianyi/models/arcane_diffusion/) | [infer.py](tianyi/models/arcane_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [Archer Diffusion (M001351)](tianyi/models/archer_diffusion/) | [infer.py](tianyi/models/archer_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7125 |
| [Classic Animation Diffusion (M001352)](tianyi/models/classic_anim_diffusion/) | [infer.py](tianyi/models/classic_anim_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.581250 |
| [Elden Ring Diffusion (M001353)](tianyi/models/elden_ring_diffusion/) | [infer.py](tianyi/models/elden_ring_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [Future Diffusion (M001354)](tianyi/models/future_diffusion/) | [infer.py](tianyi/models/future_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7125 |
| [Ghibli Diffusion (M001355)](tianyi/models/ghibli_diffusion/) | [infer.py](tianyi/models/ghibli_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Modern Disney Diffusion (M001356)](tianyi/models/mo_di_diffusion/) | [infer.py](tianyi/models/mo_di_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5499999999999999 |
| [Nitro Diffusion (M001357)](tianyi/models/nitro_diffusion/) | [infer.py](tianyi/models/nitro_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Redshift Diffusion (M001358)](tianyi/models/redshift_diffusion/) | [infer.py](tianyi/models/redshift_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.656250 |
| [Redshift Diffusion 768 (M001359)](tianyi/models/redshift_diffusion_768/) | [infer.py](tianyi/models/redshift_diffusion_768/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.512500 |
| [Spider-Verse Diffusion (M001360)](tianyi/models/spider_verse_diffusion/) | [infer.py](tianyi/models/spider_verse_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [SomethingV2 (M001364)](tianyi/models/something_v2/) | [infer.py](tianyi/models/something_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.75 |
| [SomethingV2.2 (M001365)](tianyi/models/something_v2_2/) | [infer.py](tianyi/models/something_v2_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [FLUX.2 Klein 4B 360° ERP Outpaint (M001366)](tianyi/models/klein_360_erp_outpaint/) | [infer.py](tianyi/models/klein_360_erp_outpaint/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.464 |
| [FLUX.2 Klein Schematic Relative Depth (M001368)](tianyi/models/klein_schematic_depth/) | [infer.py](tianyi/models/klein_schematic_depth/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.61 |
| [SDXL PaperCutouts DreamBooth (M001370)](tianyi/models/sdxl_paper_cutouts/) | [infer.py](tianyi/models/sdxl_paper_cutouts/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.2125 |
| [BK-SDM-Tiny (M001373)](tianyi/models/bk_sdm_tiny/) | [infer.py](tianyi/models/bk_sdm_tiny/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55 |
| [Robo Diffusion (M001374)](tianyi/models/robo_diffusion/) | [infer.py](tianyi/models/robo_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.65625 |
| [Robo Diffusion 2 Base (M001375)](tianyi/models/robo_diffusion_2_base/) | [infer.py](tianyi/models/robo_diffusion_2_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [NAI Anime v1 Curated (M001377)](tianyi/models/nai_anime_v1_curated/) | [infer.py](tianyi/models/nai_anime_v1_curated/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.700000 |
| [NAI Anime v1 Full (M001378)](tianyi/models/nai_anime_v1_full/) | [infer.py](tianyi/models/nai_anime_v1_full/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [Nucleus-Image (M001385)](tianyi/models/nucleus_image/) | [infer.py](tianyi/models/nucleus_image/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975 |
| [Basil Mix (M001386)](tianyi/models/basil_mix/) | [infer.py](tianyi/models/basil_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7562500000000001 |
| [Nunchaku SDXL (M001396)](tianyi/models/nunchaku_sdxl/) | [infer.py](tianyi/models/nunchaku_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [AmbientMix (M001441)](tianyi/models/ambientmix/) | [infer.py](tianyi/models/ambientmix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [AniFlatMix v2 (M001442)](tianyi/models/aniflatmix_v2/) | [infer.py](tianyi/models/aniflatmix_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.525 |
| [AniMix (M001443)](tianyi/models/animix/) | [infer.py](tianyi/models/animix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Small Stable Diffusion v0 (M001444)](tianyi/models/small_stable_diffusion_v0/) | [infer.py](tianyi/models/small_stable_diffusion_v0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5375 |
| [Comic Diffusion (M001445)](tianyi/models/comic_diffusion/) | [infer.py](tianyi/models/comic_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [Illustration Diffusion (M001446)](tianyi/models/illustration_diffusion/) | [infer.py](tianyi/models/illustration_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [Superhero Diffusion (M001447)](tianyi/models/superhero_diffusion/) | [infer.py](tianyi/models/superhero_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [Anime Kawai Diffusion (M001449)](tianyi/models/anime_kawai_diffusion/) | [infer.py](tianyi/models/anime_kawai_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [PaperCutCraft v1 (M001450)](tianyi/models/papercutcraft_v1/) | [infer.py](tianyi/models/papercutcraft_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6937500000000001 |
| [SD PixelArt SpriteSheet Generator (M001454)](tianyi/models/pixelart_spritesheet_generator/) | [infer.py](tianyi/models/pixelart_spritesheet_generator/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.35 |
| [Illustrious XL v0.1 (M001455)](tianyi/models/illustrious_xl_v0_1/) | [infer.py](tianyi/models/illustrious_xl_v0_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.14375 |
| [FLUX ChatGPT Ghibli LoRA (M001462)](tianyi/models/openfree_flux_ghibli/) | [infer.py](tianyi/models/openfree_flux_ghibli/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [FLUX Korea Palace LoRA (M001463)](tianyi/models/openfree_flux_korea_palace/) | [infer.py](tianyi/models/openfree_flux_korea_palace/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Ikea Instructions SDXL LoRA (M001483)](tianyi/models/ikea_instructions_xl/) | [infer.py](tianyi/models/ikea_instructions_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5125 |
| [Kontext Big Head LoRA (M001485)](tianyi/models/kontext_big_head_lora/) | [infer.py](tianyi/models/kontext_big_head_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.568 |
| [Ostris Qwen Green-Screen Inpainting (M001488)](tianyi/models/qwen_green_screen_inpainting/) | [infer.py](tianyi/models/qwen_green_screen_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.586 |
| [Watercolor Style SDXL LoRA (M001491)](tianyi/models/watercolor_style_xl/) | [infer.py](tianyi/models/watercolor_style_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.0875 |
| [Ovedrive Qwen Edit 2509 NF4 (M001505)](tianyi/models/ovedrive_qwen_edit_2509_nf4/) | [infer.py](tianyi/models/ovedrive_qwen_edit_2509_nf4/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.808 |
| [Ovedrive Qwen Edit 2511 NF4 (M001506)](tianyi/models/ovedrive_qwen_edit_2511_nf4/) | [infer.py](tianyi/models/ovedrive_qwen_edit_2511_nf4/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [Ovedrive Qwen Edit NF4 (M001507)](tianyi/models/ovedrive_qwen_edit_nf4/) | [infer.py](tianyi/models/ovedrive_qwen_edit_nf4/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.774 |
| [Product Photography Extract Clothes Kontext LoRA (M001508)](tianyi/models/extract_clothes_kontext_lora/) | [infer.py](tianyi/models/extract_clothes_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.446 |
| [LTX-2 Squish (M001509)](tianyi/models/ltx2_squish/) | [infer.py](tianyi/models/ltx2_squish/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.797951 |
| [Virtual Try-On Kontext LoRA (M001511)](tianyi/models/virtual_tryon_kontext_lora/) | [infer.py](tianyi/models/virtual_tryon_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.686 |
| [Kontext Chinese Ink (M001512)](tianyi/models/kontext_chinese_ink/) | [infer.py](tianyi/models/kontext_chinese_ink/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.724 |
| [RealVisXL V4 Inpainting (M001515)](tianyi/models/realvisxl_v4_inpainting/) | [infer.py](tianyi/models/realvisxl_v4_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.51 |
| [Plat Diffusion (M001516)](tianyi/models/plat_diffusion/) | [infer.py](tianyi/models/plat_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.25625000000000003 |
| [PVC (M001517)](tianyi/models/pvc/) | [infer.py](tianyi/models/pvc/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.39375 |
| [PVC v3 (M001518)](tianyi/models/pvc_v3/) | [infer.py](tianyi/models/pvc_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Text2Video-Zero Anime (M001520)](tianyi/models/text2video_zero_anime/) | [infer.py](tianyi/models/text2video_zero_anime/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.605544 |
| [Text2Video-Zero Arcane (M001521)](tianyi/models/text2video_zero_arcane/) | [infer.py](tianyi/models/text2video_zero_arcane/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.732785 |
| [Text2Video-Zero Avatar (M001522)](tianyi/models/text2video_zero_avatar/) | [infer.py](tianyi/models/text2video_zero_avatar/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.716808 |
| [Text2Video-Zero GTA5 (M001523)](tianyi/models/text2video_zero_gta5/) | [infer.py](tianyi/models/text2video_zero_gta5/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.416406 |
| [Texture2Albedo v2 (M001524)](tianyi/models/texture2albedo_v2/) | [infer.py](tianyi/models/texture2albedo_v2/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.768 |
| [InScene Kontext LoRA (M001531)](tianyi/models/inscene_kontext_lora/) | [infer.py](tianyi/models/inscene_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.69 |
| [Qwen Image Edit InStyle (M001533)](tianyi/models/qwen_edit_instyle/) | [infer.py](tianyi/models/qwen_edit_instyle/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.62 |
| [Qwen Image Edit InSubject (M001534)](tianyi/models/qwen_edit_insubject/) | [infer.py](tianyi/models/qwen_edit_insubject/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.784 |
| [PRX 1024 T2I Beta (M001538)](tianyi/models/prx_1024_t2i_beta/) | [infer.py](tianyi/models/prx_1024_t2i_beta/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9437500000000001 |
| [PRXPixel T2I (M001539)](tianyi/models/prxpixel_t2i/) | [infer.py](tianyi/models/prxpixel_t2i/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975 |
| [PixArt-LCM-XL/2 1024 MS (M001543)](tianyi/models/pixart_lcm_xl_2_1024_ms/) | [infer.py](tianyi/models/pixart_lcm_xl_2_1024_ms/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [PixArt-Sigma XL/2 1024 MS (M001544)](tianyi/models/pixart_sigma_xl_2_1024_ms/) | [infer.py](tianyi/models/pixart_sigma_xl_2_1024_ms/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8187500000000001 |
| [PixArt-XL/2 1024 MS (M001545)](tianyi/models/pixart_xl_2_1024_ms/) | [infer.py](tianyi/models/pixart_xl_2_1024_ms/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.775 |
| [PixArt-Sigma SDXL-VAE T5 (M001546)](tianyi/models/pixart_sigma_sdxlvae_t5/) | [infer.py](tianyi/models/pixart_sigma_sdxlvae_t5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Pixel Party XL (M001547)](tianyi/models/pixel_party_xl/) | [infer.py](tianyi/models/pixel_party_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.1375 |
| [Plants/sd-class-butterflies-32 (M001550)](tianyi/models/plants_butterflies_128/) | [infer.py](tianyi/models/plants_butterflies_128/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 391.16533817945907 |
| [Food Crit (M001551)](tianyi/models/food_crit/) | [infer.py](tianyi/models/food_crit/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [Vox2 (M001552)](tianyi/models/vox2/) | [infer.py](tianyi/models/vox2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Voxel-ish (M001553)](tianyi/models/voxel_ish/) | [infer.py](tianyi/models/voxel_ish/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.63125 |
| [Woolitize (M001554)](tianyi/models/plasmo_woolitize/) | [infer.py](tianyi/models/plasmo_woolitize/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Woolitize (M001555)](tianyi/models/woolitize/) | [infer.py](tianyi/models/woolitize/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Playground v2 1024px Aesthetic (M001556)](tianyi/models/playground_v2_1024px_aesthetic/) | [infer.py](tianyi/models/playground_v2_1024px_aesthetic/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.38125000000000003 |
| [Playground v2 512px Base (M001557)](tianyi/models/playground_v2_512px_base/) | [infer.py](tianyi/models/playground_v2_512px_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875 |
| [Playground v2.5 (M001558)](tianyi/models/playground_v2_5/) | [infer.py](tianyi/models/playground_v2_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [Canopus FLUX FaceRealism (M001568)](tianyi/models/canopus_flux_face_realism/) | [infer.py](tianyi/models/canopus_flux_face_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9125 |
| [Canopus FLUX UltraRealism 2.0 (M001569)](tianyi/models/canopus_flux_ultrarealism_2/) | [infer.py](tianyi/models/canopus_flux_ultrarealism_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [FLUX Coloring Book LoRA (M001570)](tianyi/models/prithiv_flux_coloring_book/) | [infer.py](tianyi/models/prithiv_flux_coloring_book/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9375 |
| [FLUX Product Ad Backdrop LoRA (M001572)](tianyi/models/prithiv_flux_product_ad_backdrop/) | [infer.py](tianyi/models/prithiv_flux_product_ad_backdrop/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975 |
| [Watermark Remover Kontext LoRA (M001573)](tianyi/models/watermark_remover_kontext_lora/) | [infer.py](tianyi/models/watermark_remover_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.662 |
| [FLUX Logo Design LoRA (M001574)](tianyi/models/prithiv_flux_logo_design/) | [infer.py](tianyi/models/prithiv_flux_logo_design/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [FLUX.1 Kontext Photo Restore (M001575)](tianyi/models/photo_restore_kontext/) | [infer.py](tianyi/models/photo_restore_kontext/infer.py) | [evaluate.py · ImgEdit Judge · photo restoration 50](evaluation/imgedit/evaluate.py) | 0.418 |
| [Qwen Edit 2511 Extract Outfit (M001576)](tianyi/models/qwen_edit_extract_outfit/) | [infer.py](tianyi/models/qwen_edit_extract_outfit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.44 |
| [Qwen Edit 2511 Object Remover V2 (M001577)](tianyi/models/qwen_edit_object_remover_v2/) | [infer.py](tianyi/models/qwen_edit_object_remover_v2/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.656 |
| [Qwen Edit 2511 Studio DeLight (M001578)](tianyi/models/qwen_edit_studio_delight/) | [infer.py](tianyi/models/qwen_edit_studio_delight/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.684 |
| [Qwen Edit 2511 Zoom Master (M001579)](tianyi/models/qwen_edit_zoom_master/) | [infer.py](tianyi/models/qwen_edit_zoom_master/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.602 |
| [Qwen Edit 2511 Anime (M001580)](tianyi/models/qwen_edit_2511_anime/) | [infer.py](tianyi/models/qwen_edit_2511_anime/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.574 |
| [Qwen Edit 2511 Hyper-Realistic Portrait (M001581)](tianyi/models/qwen_edit_2511_hyper_realistic_portrait/) | [infer.py](tianyi/models/qwen_edit_2511_hyper_realistic_portrait/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.46 |
| [Qwen Edit 2511 Object Adder (M001582)](tianyi/models/qwen_edit_2511_object_adder/) | [infer.py](tianyi/models/qwen_edit_2511_object_adder/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.618 |
| [Qwen Edit 2511 Object Remover (M001583)](tianyi/models/qwen_edit_2511_object_remover/) | [infer.py](tianyi/models/qwen_edit_2511_object_remover/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.722 |
| [Qwen Edit 2511 Ultra-Realistic Portrait (M001584)](tianyi/models/qwen_edit_2511_ultra_realistic_portrait/) | [infer.py](tianyi/models/qwen_edit_2511_ultra_realistic_portrait/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.662 |
| [Qwen Edit 2511 Unblur Upscale (M001585)](tianyi/models/qwen_edit_2511_unblur_upscale/) | [infer.py](tianyi/models/qwen_edit_2511_unblur_upscale/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.678 |
| [FLUX Retro Pixel LoRA (M001590)](tianyi/models/prithiv_flux_retro_pixel/) | [infer.py](tianyi/models/prithiv_flux_retro_pixel/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [FLUX Ton618 Epic Realism LoRA (M001592)](tianyi/models/prithiv_flux_ton618_epic_realism/) | [infer.py](tianyi/models/prithiv_flux_ton618_epic_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [FLUX Ton618 Only Stickers LoRA (M001593)](tianyi/models/prithiv_flux_ton618_stickers/) | [infer.py](tianyi/models/prithiv_flux_ton618_stickers/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9437500000000001 |
| [FLUX Ton618 Tarot Cards LoRA (M001594)](tianyi/models/prithiv_flux_ton618_tarot/) | [infer.py](tianyi/models/prithiv_flux_ton618_tarot/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.99375 |
| [360 Diffusion LoRA (M001595)](tianyi/models/panorama_360_diffusion_lora/) | [infer.py](tianyi/models/panorama_360_diffusion_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.50625 |
| [Openjourney (M001600)](tianyi/models/openjourney/) | [infer.py](tianyi/models/openjourney/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [Openjourney LoRA (M001601)](tianyi/models/openjourney_lora/) | [infer.py](tianyi/models/openjourney_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.65625 |
| [Openjourney v4 (M001602)](tianyi/models/openjourney_v4/) | [infer.py](tianyi/models/openjourney_v4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [Poolsuite Diffusion (M001603)](tianyi/models/poolsuite_diffusion/) | [infer.py](tianyi/models/poolsuite_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.656250 |
| [Dark Victorian Artstyle (M001606)](tianyi/models/dark_victorian_artstyle/) | [infer.py](tianyi/models/dark_victorian_artstyle/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Fantassified Icons (M001607)](tianyi/models/fantassified_icons/) | [infer.py](tianyi/models/fantassified_icons/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Kawaiinimal Icons (M001608)](tianyi/models/kawaiinimal_icons/) | [infer.py](tianyi/models/kawaiinimal_icons/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Fantassified Icons v2 (M001609)](tianyi/models/fantassified_icons_v2/) | [infer.py](tianyi/models/fantassified_icons_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.43125 |
| [Luna Diffusion (M001610)](tianyi/models/luna_diffusion/) | [infer.py](tianyi/models/luna_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [All-In-One Pixel Model (M001612)](tianyi/models/all_in_one_pixel_model/) | [infer.py](tianyi/models/all_in_one_pixel_model/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Borderlands (M001613)](tianyi/models/borderlands/) | [infer.py](tianyi/models/borderlands/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Pony V7 Base (M001614)](tianyi/models/pony_v7_base/) | [infer.py](tianyi/models/pony_v7_base/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [QuantStack FLUX.1 Kontext Q4_K_M (M001629)](tianyi/models/quantstack_kontext_gguf/) | [infer.py](tianyi/models/quantstack_kontext_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.706 |
| [QuantStack Klein 9B KV GGUF (M001631)](tianyi/models/quantstack_klein_9b_kv_gguf/) | [infer.py](tianyi/models/quantstack_klein_9b_kv_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.772 |
| [LTX 2.3 Dev GGUF (M001633)](tianyi/models/ltx23_dev_gguf/) | [infer.py](tianyi/models/ltx23_dev_gguf/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.629118 |
| [MAGREF Wan2.1 I2V Q6_K (M001635)](tianyi/models/magref_wan21_i2v_q6_k/) | [infer.py](tianyi/models/magref_wan21_i2v_q6_k/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8402773048985575 |
| [Phantom Wan 14B FusionX Q6_K (M001636)](tianyi/models/phantom_wan14b_fusionx_q6_k/) | [infer.py](tianyi/models/phantom_wan14b_fusionx_q6_k/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7691270809856161 |
| [QuantStack Qwen-Image-Edit-2509-GGUF (M001638)](tianyi/models/quantstack_qwen_image_edit_2509_gguf/) | [infer.py](tianyi/models/quantstack_qwen_image_edit_2509_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.768 |
| [QuantStack Qwen-Image-Edit-GGUF (M001639)](tianyi/models/quantstack_qwen_image_edit_gguf/) | [infer.py](tianyi/models/quantstack_qwen_image_edit_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.764 |
| [SkyReels V2 720p VACE Q3_K_S (M001641)](tianyi/models/skyreels_v2_vace_q3_k_s/) | [infer.py](tianyi/models/skyreels_v2_vace_q3_k_s/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.742861 |
| [Wan2.1 VACE 14B Q6_K (M001642)](tianyi/models/wan21_vace_q6_k/) | [infer.py](tianyi/models/wan21_vace_q6_k/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.710022 |
| [Wan2.1 I2V FusionX Q6_K (M001643)](tianyi/models/wan21_i2v_fusionx_q6_k/) | [infer.py](tianyi/models/wan21_i2v_fusionx_q6_k/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7601207805704376 |
| [Wan2.1 T2V FusionX Q6_K (M001644)](tianyi/models/wan21_t2v_fusionx_q6_k/) | [infer.py](tianyi/models/wan21_t2v_fusionx_q6_k/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.706651 |
| [Wan2.1 FusionX VACE FP8 (M001645)](tianyi/models/wan21_fusionx_vace_fp8/) | [infer.py](tianyi/models/wan21_fusionx_vace_fp8/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.841624 |
| [Wan2.2 Animate Q6_K (M001648)](tianyi/models/wan22_animate_q6_k/) | [infer.py](tianyi/models/wan22_animate_q6_k/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.747532451237077 |
| [Wan2.2 I2V A14B Q6_K (M001652)](tianyi/models/wan22_i2v_a14b_q6_k/) | [infer.py](tianyi/models/wan22_i2v_a14b_q6_k/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.851489 |
| [Wan2.2 T2V A14B Q4_K_M (M001654)](tianyi/models/wan22_t2v_a14b_q4_k_m/) | [infer.py](tianyi/models/wan22_t2v_a14b_q4_k_m/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.657639 |
| [Wan2.2 TI2V 5B Q6_K (M001655)](tianyi/models/wan22_ti2v_5b_q6_k/) | [infer.py](tianyi/models/wan22_ti2v_5b_q6_k/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.6739927752910322 |
| [Kurzgesagt Style Finetune (M001657)](tianyi/models/kurzgesagt_style_finetune/) | [infer.py](tianyi/models/kurzgesagt_style_finetune/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.63125 |
| [Qwen Image Edit (M001660)](tianyi/models/qwen_image_edit/) | [infer.py](tianyi/models/qwen_image_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.746 |
| [Qwen Image Edit 2511 (M001662)](tianyi/models/qwen_image_edit_2511/) | [infer.py](tianyi/models/qwen_image_edit_2511/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.754 |
| [Qwen2.5-VL 3B Instruct (M001664)](tianyi/models/qwen25_vl_3b_instruct/) | [infer.py](tianyi/models/qwen25_vl_3b_instruct/infer.py) | [evaluate.py · COCO25 CIDEr-D](evaluation/coco_caption/evaluate.py) | 0.861716 |
| [Qwen2.5-VL 7B Instruct (M001665)](tianyi/models/qwen25_vl_7b_instruct/) | [infer.py](tianyi/models/qwen25_vl_7b_instruct/infer.py) | [evaluate.py · COCO25 CIDEr-D](evaluation/coco_caption/evaluate.py) | 0.382869 |
| [Qwen3-VL 4B Instruct (M001668)](tianyi/models/qwen3_vl_4b_instruct/) | [infer.py](tianyi/models/qwen3_vl_4b_instruct/infer.py) | [evaluate.py · COCO25 CIDEr-D](evaluation/coco_caption/evaluate.py) | 0.299030 |
| [Qwen3-VL 8B Instruct (M001669)](tianyi/models/qwen3_vl_8b_instruct/) | [infer.py](tianyi/models/qwen3_vl_8b_instruct/infer.py) | [evaluate.py · COCO25 CIDEr-D](evaluation/coco_caption/evaluate.py) | 0.462366 |
| [Radames InstructPix2Pix (M001670)](tianyi/models/radames_instruct_pix2pix/) | [infer.py](tianyi/models/radames_instruct_pix2pix/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.512 |
| [SD x4 Upscaler Img2Img (M001671)](tianyi/models/sd_x4_upscaler_img2img/) | [infer.py](tianyi/models/sd_x4_upscaler_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.416 |
| [Rae Diffusion XL v2 (M001672)](tianyi/models/rae_diffusion_xl_v2/) | [infer.py](tianyi/models/rae_diffusion_xl_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.48750000000000004 |
| [Remade Arc Shot (M001692)](tianyi/models/remade_arc_shot/) | [infer.py](tianyi/models/remade_arc_shot/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8417204886860692 |
| [Remade Car Chase (M001694)](tianyi/models/remade_car_chase/) | [infer.py](tianyi/models/remade_car_chase/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8184574315070771 |
| [Remade Crane Up (M001695)](tianyi/models/remade_crane_up/) | [infer.py](tianyi/models/remade_crane_up/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7981337661827805 |
| [Remade Electrify (M001702)](tianyi/models/remade_electrify/) | [infer.py](tianyi/models/remade_electrify/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8547403218423305 |
| [Remade Explode (M001703)](tianyi/models/remade_explode/) | [infer.py](tianyi/models/remade_explode/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8141710415882969 |
| [Remade Puppy (M001718)](tianyi/models/remade_puppy/) | [infer.py](tianyi/models/remade_puppy/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7971237891902884 |
| [FLUX Coloring Book LoRA (M001726)](tianyi/models/renderartist_flux_coloring_book/) | [infer.py](tianyi/models/renderartist_flux_coloring_book/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [FLUX Retro Comic LoRA (M001727)](tianyi/models/renderartist_flux_retro_comic/) | [infer.py](tianyi/models/renderartist_flux_retro_comic/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9437500000000001 |
| [FLUX Toy Box LoRA (M001730)](tianyi/models/renderartist_flux_toy_box/) | [infer.py](tianyi/models/renderartist_flux_toy_box/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Zoom Out Kontext LoRA (M001731)](tianyi/models/zoom_out_kontext_lora/) | [infer.py](tianyi/models/zoom_out_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.666 |
| [Turnaround Sheet Kontext LoRA (M001732)](tianyi/models/turnaround_sheet_kontext_lora/) | [infer.py](tianyi/models/turnaround_sheet_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.666 |
| [Dreambox Mix (M001736)](tianyi/models/dreambox_mix/) | [infer.py](tianyi/models/dreambox_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.56875 |
| [Nail Set Diffuser (M001737)](tianyi/models/nail_set_diffuser/) | [infer.py](tianyi/models/nail_set_diffuser/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6499999999999999 |
| [Japanese Stable Diffusion (M001738)](tianyi/models/japanese_stable_diffusion/) | [infer.py](tianyi/models/japanese_stable_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.13125 |
| [ICEdit Normal LoRA (M001739)](tianyi/models/icedit_normal_lora/) | [infer.py](tianyi/models/icedit_normal_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.622 |
| [SemiRealMix (M001747)](tianyi/models/semi_real_mix/) | [infer.py](tianyi/models/semi_real_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7125 |
| [Qwen Edit 2509 Chibi Style (M001752)](tianyi/models/qwen_edit_chibi_style/) | [infer.py](tianyi/models/qwen_edit_chibi_style/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.55 |
| [Juggernaut X v10 (M001755)](tianyi/models/juggernaut_x_v10/) | [infer.py](tianyi/models/juggernaut_x_v10/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Juggernaut XI v11 (M001756)](tianyi/models/juggernaut_xi_v11/) | [infer.py](tianyi/models/juggernaut_xi_v11/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Juggernaut XL Lightning (M001757)](tianyi/models/juggernaut_xl_lightning/) | [infer.py](tianyi/models/juggernaut_xl_lightning/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [Juggernaut XL v9 (M001758)](tianyi/models/juggernaut_xl_v9/) | [infer.py](tianyi/models/juggernaut_xl_v9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [RuneXX LTX-2.3 Workflows (M001760)](tianyi/models/ltx23_runexx_workflows/) | [infer.py](tianyi/models/ltx23_runexx_workflows/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.844186 |
| [Runware Qwen Image Edit (M001761)](tianyi/models/runware_qwen_image_edit/) | [infer.py](tianyi/models/runware_qwen_image_edit/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.754 |
| [Runway Stable Diffusion v1.5 (M001762)](tianyi/models/runway_stable_diffusion_v1_5/) | [infer.py](tianyi/models/runway_stable_diffusion_v1_5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [EvoSDXL-JP v1 (M001768)](tianyi/models/evo_sdxl_jp/) | [infer.py](tianyi/models/evo_sdxl_jp/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.4 |
| [Wan2.1 T2V 1.3B F16 GGUF (M001769)](tianyi/models/wan21_t2v_1_3b_f16_gguf/) | [infer.py](tianyi/models/wan21_t2v_1_3b_f16_gguf/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.722469 |
| [SamDoesArt v3 (M001773)](tianyi/models/samdoesart_v3/) | [infer.py](tianyi/models/samdoesart_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.35624999999999996 |
| [FLUX.1-dev Edit v0 (M001776)](tianyi/models/flux_dev_edit_v0/) | [infer.py](tianyi/models/flux_dev_edit_v0/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.52 |
| [FLUX.1 Merged (M001777)](tianyi/models/flux_1_merged/) | [infer.py](tianyi/models/flux_1_merged/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.95 |
| [Chilled Remix v2 (M001781)](tianyi/models/chilled_remix/) | [infer.py](tianyi/models/chilled_remix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [SDXL Flash (M001786)](tianyi/models/sdxl_flash/) | [infer.py](tianyi/models/sdxl_flash/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [Disco Diffusion Style (M001787)](tianyi/models/disco_diffusion_style/) | [infer.py](tianyi/models/disco_diffusion_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.643750 |
| [Hergé Style (M001788)](tianyi/models/herge_style/) | [infer.py](tianyi/models/herge_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.743750 |
| [Stable Diffusion 2 Inpainting (M001789)](tianyi/models/sd2_inpainting/) | [infer.py](tianyi/models/sd2_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.456 |
| [SeaArt Furry XL (M001790)](tianyi/models/seaart_furry_xl/) | [infer.py](tianyi/models/seaart_furry_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55625 |
| [Segmind Vega (M001799)](tianyi/models/segmind_vega/) | [infer.py](tianyi/models/segmind_vega/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [Segmind VegaRT (M001800)](tianyi/models/segmind_vega_rt/) | [infer.py](tianyi/models/segmind_vega_rt/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [SegMoE SD 4×2 v0 (M001801)](tianyi/models/segmoe_sd_4x2_v0/) | [infer.py](tianyi/models/segmoe_sd_4x2_v0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8187500000000001 |
| [Small Stable Diffusion (M001802)](tianyi/models/small_sd/) | [infer.py](tianyi/models/small_sd/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.737500 |
| [SSD-1B (M001803)](tianyi/models/ssd_1b/) | [infer.py](tianyi/models/ssd_1b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8187500000000001 |
| [Segmind Tiny-SD (M001804)](tianyi/models/tiny_sd/) | [infer.py](tianyi/models/tiny_sd/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.687500 |
| [Paragon V1.0 (M001806)](tianyi/models/paragon_v1_0/) | [infer.py](tianyi/models/paragon_v1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Realistic Vision V1.3 (M001807)](tianyi/models/realistic_vision_v1_3/) | [infer.py](tianyi/models/realistic_vision_v1_3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Realistic Vision v1.4 (M001808)](tianyi/models/realistic_vision_v1_4/) | [infer.py](tianyi/models/realistic_vision_v1_4/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Realistic Vision V2.0 (M001809)](tianyi/models/realistic_vision_v2_0/) | [infer.py](tianyi/models/realistic_vision_v2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Realistic Vision V3.0 VAE (M001810)](tianyi/models/realistic_vision_v3_0_vae/) | [infer.py](tianyi/models/realistic_vision_v3_0_vae/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [Realistic Vision v4.0 (M001811)](tianyi/models/realistic_vision_v4_0/) | [infer.py](tianyi/models/realistic_vision_v4_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Realistic Vision V4.0 noVAE (M001812)](tianyi/models/realistic_vision_v4_0_novae/) | [infer.py](tianyi/models/realistic_vision_v4_0_novae/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.74375 |
| [Realistic Vision V5.0 noVAE (M001813)](tianyi/models/realistic_vision_v5_0_novae/) | [infer.py](tianyi/models/realistic_vision_v5_0_novae/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Realistic Vision V5.1 noVAE (M001814)](tianyi/models/realistic_vision_v5_1_novae/) | [infer.py](tianyi/models/realistic_vision_v5_1_novae/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.75 |
| [Realistic Vision V6.0 B1 noVAE (M001815)](tianyi/models/realistic_vision_v6_0_b1_novae/) | [infer.py](tianyi/models/realistic_vision_v6_0_b1_novae/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6875 |
| [RealVisXL V1.0 (M001816)](tianyi/models/realvis_xl_v1_0/) | [infer.py](tianyi/models/realvis_xl_v1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.825 |
| [RealVisXL V2.0 (M001817)](tianyi/models/realvis_xl_v2_0/) | [infer.py](tianyi/models/realvis_xl_v2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [RealVisXL V3.0 (M001818)](tianyi/models/realvis_xl_v3_0/) | [infer.py](tianyi/models/realvis_xl_v3_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [RealVisXL V3.0 Turbo (M001819)](tianyi/models/realvis_xl_v3_0_turbo/) | [infer.py](tianyi/models/realvis_xl_v3_0_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8187500000000001 |
| [RealVisXL V4.0 (M001820)](tianyi/models/realvis_xl_v4_0/) | [infer.py](tianyi/models/realvis_xl_v4_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [RealVisXL V5.0 (M001821)](tianyi/models/realvis_xl_v5_0/) | [infer.py](tianyi/models/realvis_xl_v5_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [RealVisXL v5.0 Lightning (M001822)](tianyi/models/realvis_xl_v5_0_lightning/) | [infer.py](tianyi/models/realvis_xl_v5_0_lightning/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.84375 |
| [Midjourney Graffiti (M001825)](tianyi/models/midjourney_graffiti/) | [infer.py](tianyi/models/midjourney_graffiti/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [MidJourney PaperCut (M001826)](tianyi/models/midjourney_papercut/) | [infer.py](tianyi/models/midjourney_papercut/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5 |
| [Midjourney v4 PaintArt (M001827)](tianyi/models/midjourney_paintart/) | [infer.py](tianyi/models/midjourney_paintart/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.68125 |
| [Shakker FLUX ControlNet Depth (M001834)](tianyi/models/shakker_flux_controlnet_depth/) | [infer.py](tianyi/models/shakker_flux_controlnet_depth/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.83125 |
| [Shakker FLUX Add Details (M001837)](tianyi/models/shakker_flux_add_details/) | [infer.py](tianyi/models/shakker_flux_add_details/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.893750 |
| [Shakker FLUX AntiBlur (M001838)](tianyi/models/shakker_flux_antiblur/) | [infer.py](tianyi/models/shakker_flux_antiblur/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.975000 |
| [Shakker FLUX Children Simple Sketch (M001839)](tianyi/models/shakker_flux_children_simple_sketch/) | [infer.py](tianyi/models/shakker_flux_children_simple_sketch/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.943750 |
| [Shakker FLUX Dark Fantasy (M001840)](tianyi/models/shakker_flux_dark_fantasy/) | [infer.py](tianyi/models/shakker_flux_dark_fantasy/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.900000 |
| [Shakker FLUX Live 3D (M001841)](tianyi/models/shakker_flux_live_3d/) | [infer.py](tianyi/models/shakker_flux_live_3d/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.825 |
| [Shakker FLUX Logo Design (M001842)](tianyi/models/shakker_flux_logo_design/) | [infer.py](tianyi/models/shakker_flux_logo_design/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.812500 |
| [Shakker FLUX One-Click Creative Template (M001843)](tianyi/models/shakker_flux_creative_template/) | [infer.py](tianyi/models/shakker_flux_creative_template/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.850000 |
| [Shakker FLUX Text Poster (M001844)](tianyi/models/shakker_flux_text_poster/) | [infer.py](tianyi/models/shakker_flux_text_poster/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.850000 |
| [Shakker FLUX Vector Journey (M001845)](tianyi/models/shakker_flux_vector_journey/) | [infer.py](tianyi/models/shakker_flux_vector_journey/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.968750 |
| [Versatile Diffusion Dual Guided (M001852)](tianyi/models/versatile_diffusion_dual_guided/) | [infer.py](tianyi/models/versatile_diffusion_dual_guided/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.518 |
| [MMD V1-18 Model Merge Alpha (M001853)](tianyi/models/mmd_v1_18_alpha/) | [infer.py](tianyi/models/mmd_v1_18_alpha/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.4625 |
| [Realistic Skin Style (M001854)](tianyi/models/realistic_skin_style/) | [infer.py](tianyi/models/realistic_skin_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.45625 |
| [Waifu-Inpaint-XL (M001855)](tianyi/models/waifu_inpaint_xl/) | [infer.py](tianyi/models/waifu_inpaint_xl/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.402 |
| [OmniGen v1 (M001856)](tianyi/models/omnigen_v1/) | [infer.py](tianyi/models/omnigen_v1/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.654 |
| [OpenNiji (M001858)](tianyi/models/open_niji/) | [infer.py](tianyi/models/open_niji/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [LCM Dreamshaper v7 (M001871)](tianyi/models/lcm_dreamshaper_v7/) | [infer.py](tianyi/models/lcm_dreamshaper_v7/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875 |
| [SkyReels V2 DF 14B 540p (M001885)](tianyi/models/skyreels_v2_df_14b_540p/) | [infer.py](tianyi/models/skyreels_v2_df_14b_540p/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.669347 |
| [SkyReels V2 I2V 1.3B 540P Native (M001887)](tianyi/models/skyreels_v2_i2v_1_3b_540p_native/) | [infer.py](tianyi/models/skyreels_v2_i2v_1_3b_540p_native/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8502409204701771 |
| [SkyReels V2 T2V 14B 720p (M001891)](tianyi/models/skyreels_v2_t2v_14b_720p/) | [infer.py](tianyi/models/skyreels_v2_t2v_14b_720p/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.683843 |
| [SD 1.5 DALLE-2 (M001895)](tianyi/models/sd15_dalle2/) | [infer.py](tianyi/models/sd15_dalle2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6937500000000001 |
| [LTX 2.3 Product Commercial (M001896)](tianyi/models/ltx23_product_commercial/) | [infer.py](tianyi/models/ltx23_product_commercial/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.54397 |
| [SPO SDXL 4k-p 10ep (M001900)](tianyi/models/spo_sdxl_4k_10ep/) | [infer.py](tianyi/models/spo_sdxl_4k_10ep/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.4625 |
| [SDXL depth Control-LoRA rank 128 (M001902)](tianyi/models/control_lora_depth_128_sdxl/) | [infer.py](tianyi/models/control_lora_depth_128_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [Japanese Stable Diffusion XL (M001903)](tianyi/models/japanese_stable_diffusion_xl/) | [infer.py](tianyi/models/japanese_stable_diffusion_xl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.275 |
| [SD-Turbo img2img (M001904)](tianyi/models/sd_turbo_img2img/) | [infer.py](tianyi/models/sd_turbo_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.546 |
| [SD VAE FT EMA (M001906)](tianyi/models/sd_vae_ft_ema_original/) | [infer.py](tianyi/models/sd_vae_ft_ema_original/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [SD VAE FT MSE (M001908)](tianyi/models/sd_vae_ft_mse_original/) | [infer.py](tianyi/models/sd_vae_ft_mse_original/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.61875 |
| [SDXL-Turbo img2img (M001909)](tianyi/models/sdxl_turbo_img2img/) | [infer.py](tianyi/models/sdxl_turbo_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.586 |
| [Stable Cascade (M001912)](tianyi/models/stable_cascade/) | [infer.py](tianyi/models/stable_cascade/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [Stable Diffusion 3 Medium img2img (M001915)](tianyi/models/sd3_medium_img2img/) | [infer.py](tianyi/models/sd3_medium_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.474 |
| [Stable Diffusion 3.5 Medium (M001921)](tianyi/models/stable_diffusion_3_5_medium/) | [infer.py](tianyi/models/stable_diffusion_3_5_medium/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Stable Diffusion XL Base 0.9 (M001924)](tianyi/models/sdxl_base_0_9/) | [infer.py](tianyi/models/sdxl_base_0_9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.3125 |
| [SDXL Base 1.0 img2img (M001925)](tianyi/models/sdxl_base_1_img2img/) | [infer.py](tianyi/models/sdxl_base_1_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.512 |
| [Stable Diffusion XL Refiner 0.9 (M001926)](tianyi/models/sdxl_refiner_0_9/) | [infer.py](tianyi/models/sdxl_refiner_0_9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [SDXL Refiner 1.0 image-to-image (M001927)](tianyi/models/sdxl_refiner_1_img2img/) | [infer.py](tianyi/models/sdxl_refiner_1_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.524 |
| [Stable Video Diffusion Img2Vid (M001930)](tianyi/models/stable_video_diffusion_img2vid/) | [infer.py](tianyi/models/stable_video_diffusion_img2vid/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.78269 |
| [Stable Video Diffusion XT (M001931)](tianyi/models/stable_video_diffusion_xt/) | [infer.py](tianyi/models/stable_video_diffusion_xt/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8420481555038675 |
| [Stable Diffusion 1.5 Inpainting (M001937)](tianyi/models/sd15_inpainting/) | [infer.py](tianyi/models/sd15_inpainting/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.474 |
| [Stable Diffusion 1.5 Diffusers img2img (M001938)](tianyi/models/sd15_diffusers_img2img/) | [infer.py](tianyi/models/sd15_diffusers_img2img/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.506 |
| [Anything v5 (M001943)](tianyi/models/anything_v5/) | [infer.py](tianyi/models/anything_v5/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.75 |
| [Disney Pixar Cartoon (M001944)](tianyi/models/disney_pixar_cartoon/) | [infer.py](tianyi/models/disney_pixar_cartoon/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [MKLAN XXX NSFW Pony (M001946)](tianyi/models/mklan_xxx_nsfw_pony/) | [infer.py](tianyi/models/mklan_xxx_nsfw_pony/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [OmniGenXL NSFW/SFW (M001947)](tianyi/models/omnigenxl_nsfw_sfw/) | [infer.py](tianyi/models/omnigenxl_nsfw_sfw/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.85 |
| [Realistic Vision v5.1 (M001948)](tianyi/models/realistic_vision_v51/) | [infer.py](tianyi/models/realistic_vision_v51/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8 |
| [StableDiffusionVN FLUX Dev v1 (M001949)](tianyi/models/sdvn_flux_dev_v1/) | [infer.py](tianyi/models/sdvn_flux_dev_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.86875 |
| [iOS Emoji Kontext LoRA (M001952)](tianyi/models/ios_emoji_kontext_lora/) | [infer.py](tianyi/models/ios_emoji_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.458 |
| [General Remover Kontext LoRA (M001953)](tianyi/models/general_remover_kontext_lora/) | [infer.py](tianyi/models/general_remover_kontext_lora/infer.py) | [evaluate.py · ImgEdit Judge · object removal 50](evaluation/imgedit/evaluate.py) | 0.646 |
| [Qwen Edit 2509 Upscale2K (M001954)](tianyi/models/qwen_edit_2509_upscale_2k/) | [infer.py](tianyi/models/qwen_edit_2509_upscale_2k/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.404 |
| [Qwen Edit 2511 Upscale2K (M001955)](tianyi/models/qwen_edit_2511_upscale_2k/) | [infer.py](tianyi/models/qwen_edit_2511_upscale_2k/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.37 |
| [Qwen Edit General Remover (M001956)](tianyi/models/qwen_edit_general_remover/) | [infer.py](tianyi/models/qwen_edit_general_remover/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.64 |
| [Norweigen Fjords (M001958)](tianyi/models/norweigen_fjords/) | [infer.py](tianyi/models/norweigen_fjords/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.60625 |
| [FLUX Animex v2 LoRA (M001970)](tianyi/models/strangerzone_flux_animex_v2/) | [infer.py](tianyi/models/strangerzone_flux_animex_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [FLUX Cute 3D Kawaii LoRA (M001971)](tianyi/models/strangerzone_flux_cute_3d_kawaii/) | [infer.py](tianyi/models/strangerzone_flux_cute_3d_kawaii/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.89375 |
| [FLUX Ghibli Art LoRA (M001972)](tianyi/models/strangerzone_flux_ghibli_art/) | [infer.py](tianyi/models/strangerzone_flux_ghibli_art/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8875 |
| [FLUX Icon Kit LoRA (M001973)](tianyi/models/strangerzone_flux_icon_kit/) | [infer.py](tianyi/models/strangerzone_flux_icon_kit/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [FLUX Isometric 3D LoRA (M001974)](tianyi/models/strangerzone_flux_isometric_3d/) | [infer.py](tianyi/models/strangerzone_flux_isometric_3d/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9125 |
| [FLUX Midjourney Mix LoRA (M001975)](tianyi/models/strangerzone_flux_midjourney_mix/) | [infer.py](tianyi/models/strangerzone_flux_midjourney_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.875 |
| [FLUX Midjourney Mix2 LoRA (M001976)](tianyi/models/strangerzone_flux_midjourney_mix2/) | [infer.py](tianyi/models/strangerzone_flux_midjourney_mix2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.99375 |
| [FLUX Sketch Smudge LoRA (M001977)](tianyi/models/strangerzone_flux_sketch_smudge/) | [infer.py](tianyi/models/strangerzone_flux_sketch_smudge/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.925 |
| [FLUX Super Realism LoRA (M001978)](tianyi/models/strangerzone_flux_super_realism/) | [infer.py](tianyi/models/strangerzone_flux_super_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9375 |
| [StrangerZone FLUX Ultimate LoRA Collection (2021 Art) (M001979)](tianyi/models/strangerzone_flux_2021_art/) | [infer.py](tianyi/models/strangerzone_flux_2021_art/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [FLUX Ghibli Cartoon LoRA (M001980)](tianyi/models/strangerzone_flux_ghibli_cartoon/) | [infer.py](tianyi/models/strangerzone_flux_ghibli_cartoon/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.925 |
| [Qwen Image Edit LoRA Collection (M001982)](tianyi/models/qwen_edit_lora_collection/) | [infer.py](tianyi/models/qwen_edit_lora_collection/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.748 |
| [7th Test (M001995)](tianyi/models/seventh_test/) | [infer.py](tianyi/models/seventh_test/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.71875 |
| [Sygil Diffusion (M001998)](tianyi/models/sygil_diffusion/) | [infer.py](tianyi/models/sygil_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Extract Clothes Kontext LoRA V2 (M002002)](tianyi/models/extract_clothes_v2_kontext_lora/) | [infer.py](tianyi/models/extract_clothes_v2_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.734 |
| [Qwen Edit 2509 Book Flatten and Crop (M002005)](tianyi/models/qwen_edit_book_flatten/) | [infer.py](tianyi/models/qwen_edit_book_flatten/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.764 |
| [Ranma Diffusion (M002008)](tianyi/models/ranma_diffusion/) | [infer.py](tianyi/models/ranma_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7625 |
| [HunyuanDiT v1.2 (M002010)](tianyi/models/hunyuandit_v1_2/) | [infer.py](tianyi/models/hunyuandit_v1_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9624999999999999 |
| [T2I-Adapter Canny for SDXL (M002047)](tianyi/models/t2i_adapter_canny_sdxl/) | [infer.py](tianyi/models/t2i_adapter_canny_sdxl/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.54 |
| [SDXL T2I-Adapter MiDaS Depth (M002048)](tianyi/models/t2i_adapter_midas_sdxl/) | [infer.py](tianyi/models/t2i_adapter_midas_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.64375 |
| [SDXL T2I-Adapter PiDiNet Sketch (M002052)](tianyi/models/t2i_adapter_pidinet_sdxl/) | [infer.py](tianyi/models/t2i_adapter_pidinet_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6375 |
| [Illustrij v17 (M002055)](tianyi/models/illustrij_v17/) | [infer.py](tianyi/models/illustrij_v17/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.81875 |
| [tenperformer/butterfly_gen_model_diffusion (M002056)](tianyi/models/tenperformer_butterfly_diffusion/) | [infer.py](tianyi/models/tenperformer_butterfly_diffusion/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 228.15971551406903 |
| [TensorArt Stable Diffusion 3.5 Medium Turbo (M002058)](tianyi/models/sd_3_5_medium_turbo/) | [infer.py](tianyi/models/sd_3_5_medium_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.91875 |
| [Depth Reference Fusion Kontext LoRA (M002063)](tianyi/models/depth_reference_fusion_kontext_lora/) | [infer.py](tianyi/models/depth_reference_fusion_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.724 |
| [RefControl Pose Kontext LoRA (M002065)](tianyi/models/refcontrol_pose_kontext_lora/) | [infer.py](tianyi/models/refcontrol_pose_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.686 |
| [FLUX.2 Klein RefControl Canny (M002066)](tianyi/models/klein_refcontrol_canny/) | [infer.py](tianyi/models/klein_refcontrol_canny/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.754 |
| [FLUX.2 Klein RefControl Depth (M002067)](tianyi/models/klein_refcontrol_depth/) | [infer.py](tianyi/models/klein_refcontrol_depth/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.758 |
| [EveryJourney SDXL 0.9 (M002070)](tianyi/models/everyjourney_sdxl_0_9/) | [infer.py](tianyi/models/everyjourney_sdxl_0_9/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.80625 |
| [FantasyMix (M002071)](tianyi/models/fantasy_mix/) | [infer.py](tianyi/models/fantasy_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [HARDblend (M002072)](tianyi/models/hardblend/) | [infer.py](tianyi/models/hardblend/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [HRRZG Style (M002073)](tianyi/models/hrrzg_style/) | [infer.py](tianyi/models/hrrzg_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Papercut SDXL (M002074)](tianyi/models/papercut_sdxl/) | [infer.py](tianyi/models/papercut_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.650000 |
| [SDXL DPO Turbo (M002078)](tianyi/models/sdxl_dpo_turbo/) | [infer.py](tianyi/models/sdxl_dpo_turbo/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.8125 |
| [UniDiffuser v1 (M002080)](tianyi/models/unidiffuser_v1/) | [infer.py](tianyi/models/unidiffuser_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [THUDM CogVideoX-2B (M002081)](tianyi/models/thudm_cogvideox_2b/) | [infer.py](tianyi/models/thudm_cogvideox_2b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.704237 |
| [THUDM CogVideoX-5B I2V (M002082)](tianyi/models/thudm_cogvideox_5b_i2v/) | [infer.py](tianyi/models/thudm_cogvideox_5b_i2v/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.86897 |
| [China Chic Illustration (M002085)](tianyi/models/china_chic_illustration/) | [infer.py](tianyi/models/china_chic_illustration/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [InstructPix2Pix (M002086)](tianyi/models/instruct_pix2pix/) | [infer.py](tianyi/models/instruct_pix2pix/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.518 |
| [Qwen Edit Skin (M002088)](tianyi/models/qwen_edit_skin/) | [infer.py](tianyi/models/qwen_edit_skin/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.692 |
| [Qwen Edit 2509 Flat Log Color (M002089)](tianyi/models/qwen_edit_flat_log_color/) | [infer.py](tianyi/models/qwen_edit_flat_log_color/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.594 |
| [Cornflower v7 (M002093)](tianyi/models/cornflower_v7/) | [infer.py](tianyi/models/cornflower_v7/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5874999999999999 |
| [Qwen Edit 2511 3D Style (M002094)](tianyi/models/qwen_edit_2511_3d_style/) | [infer.py](tianyi/models/qwen_edit_2511_3d_style/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.676 |
| [CloneDiffusion (M002097)](tianyi/models/clone_diffusion/) | [infer.py](tianyi/models/clone_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.625 |
| [Supermarionation (M002107)](tianyi/models/supermarionation/) | [infer.py](tianyi/models/supermarionation/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5875 |
| [FLUX Modern Pixel Art LoRA (M002110)](tianyi/models/umeairt_flux_modern_pixel_art/) | [infer.py](tianyi/models/umeairt_flux_modern_pixel_art/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9375 |
| [Unsloth FLUX.1 Kontext Q4_K_M (M002118)](tianyi/models/unsloth_kontext_gguf/) | [infer.py](tianyi/models/unsloth_kontext_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.692 |
| [unsloth FLUX.2-klein-4B-GGUF (M002120)](tianyi/models/unsloth_flux2_klein_4b_gguf/) | [infer.py](tianyi/models/unsloth_flux2_klein_4b_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.758 |
| [unsloth FLUX.2-klein-9B-GGUF (M002121)](tianyi/models/unsloth_flux2_klein_9b_gguf/) | [infer.py](tianyi/models/unsloth_flux2_klein_9b_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.806 |
| [unsloth FLUX.2-klein-base-4B-GGUF (M002122)](tianyi/models/unsloth_flux2_klein_base_4b_gguf/) | [infer.py](tianyi/models/unsloth_flux2_klein_base_4b_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.722 |
| [unsloth FLUX.2-klein-base-9B-GGUF (M002123)](tianyi/models/unsloth_flux2_klein_base_9b_gguf/) | [infer.py](tianyi/models/unsloth_flux2_klein_base_9b_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.798 |
| [unsloth Qwen-Image-Edit-2509-GGUF (M002128)](tianyi/models/unsloth_qwen_image_edit_2509_gguf/) | [infer.py](tianyi/models/unsloth_qwen_image_edit_2509_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.78 |
| [unsloth Qwen-Image-Edit-2511-GGUF (M002129)](tianyi/models/unsloth_qwen_image_edit_2511_gguf/) | [infer.py](tianyi/models/unsloth_qwen_image_edit_2511_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.758 |
| [FLUX.2 Klein Base 9B Distillation LoRA (M002136)](tianyi/models/klein_base_9b_distill_lora/) | [infer.py](tianyi/models/klein_base_9b_distill_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.752 |
| [vafipas663 Qwen-Edit-2509-Upscale-LoRA (M002137)](tianyi/models/qwen_edit_2509_upscale_lora/) | [infer.py](tianyi/models/qwen_edit_2509_upscale_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.802 |
| [Emoji Diffusion (M002138)](tianyi/models/emoji_diffusion/) | [infer.py](tianyi/models/emoji_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675000 |
| [SD WikiArt v2 (M002139)](tianyi/models/sd_wikiart_v2/) | [infer.py](tianyi/models/sd_wikiart_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.631250 |
| [vantagewithai FireRed-Image-Edit-1.1-GGUF (M002141)](tianyi/models/firered_image_edit_1_1_gguf/) | [infer.py](tianyi/models/firered_image_edit_1_1_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.79 |
| [LTX 2.3 10Eros v1.2 GGUF (M002146)](tianyi/models/ltx_10eros_v1_2_gguf/) | [infer.py](tianyi/models/ltx_10eros_v1_2_gguf/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.776457 |
| [LTX 2.3 10Eros v1.4 GGUF (M002147)](tianyi/models/ltx_10eros_v1_4_gguf/) | [infer.py](tianyi/models/ltx_10eros_v1_4_gguf/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.6269737068757112 |
| [LTX 2.3 10Eros v1 GGUF (M002148)](tianyi/models/ltx_10eros_v1_gguf/) | [infer.py](tianyi/models/ltx_10eros_v1_gguf/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.773117645513437 |
| [LTX 2.3 10Eros v1 FP8 Split (M002149)](tianyi/models/ltx_10eros_v1_split/) | [infer.py](tianyi/models/ltx_10eros_v1_split/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.748861090092603 |
| [vantagewithai Qwen-Image-Edit-2511-GGUF (M002150)](tianyi/models/vantage_qwen_image_edit_2511_gguf/) | [infer.py](tianyi/models/vantage_qwen_image_edit_2511_gguf/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.762 |
| [VDO Stable Video Diffusion XT 1.1 (M002164)](tianyi/models/vdo_svd_xt_1_1/) | [infer.py](tianyi/models/vdo_svd_xt_1_1/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8221326321652971 |
| [FLUX Realism LoRA (M002168)](tianyi/models/videoaditor_flux_realism/) | [infer.py](tianyi/models/videoaditor_flux_realism/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.1625 |
| [BG Visual Novel v0.3 (M002170)](tianyi/models/bg_visualnovel_v03/) | [infer.py](tianyi/models/bg_visualnovel_v03/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.55 |
| [Fantasy Card Diffusion (M002174)](tianyi/models/fantasy_card_diffusion/) | [infer.py](tianyi/models/fantasy_card_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.75 |
| [LTX 2.3 90s Animation (M002176)](tianyi/models/ltx23_90s_animation/) | [infer.py](tianyi/models/ltx23_90s_animation/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.617616 |
| [LTX 2.3 Claymation (M002177)](tianyi/models/ltx23_claymation/) | [infer.py](tianyi/models/ltx23_claymation/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.565091 |
| [LTX 2.3 Fantasy Realism (M002180)](tianyi/models/ltx23_fantasy_realism/) | [infer.py](tianyi/models/ltx23_fantasy_realism/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.679875 |
| [LTX 2.3 Pixar Toon (M002181)](tianyi/models/ltx23_pixar_toon/) | [infer.py](tianyi/models/ltx23_pixar_toon/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.670836 |
| [LTX 2.3 Post-Apocalyptic (M002182)](tianyi/models/ltx23_post_apocalyptic/) | [infer.py](tianyi/models/ltx23_post_apocalyptic/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.696253 |
| [LTX 2.3 Soft Enhance (M002183)](tianyi/models/ltx23_soft_enhance/) | [infer.py](tianyi/models/ltx23_soft_enhance/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.583035 |
| [ShiratakiMix (M002185)](tianyi/models/shirataki_mix/) | [infer.py](tianyi/models/shirataki_mix/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.56875 |
| [Waifu Diffusion 1.5 Beta (M002189)](tianyi/models/wd_1_5_beta/) | [infer.py](tianyi/models/wd_1_5_beta/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7125 |
| [Waifu Diffusion 1.5 Beta 2 (M002190)](tianyi/models/wd_1_5_beta2/) | [infer.py](tianyi/models/wd_1_5_beta2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6625 |
| [Waifu Diffusion 1.5 Beta 3 (M002191)](tianyi/models/wd_1_5_beta3/) | [infer.py](tianyi/models/wd_1_5_beta3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [Wan2.1 I2V 14B (LightX2V) (M002193)](tianyi/models/wan21_lightx2v_i2v_14b/) | [infer.py](tianyi/models/wan21_lightx2v_i2v_14b/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.80281 |
| [Wan2.1 I2V 14B 480P Diffusers (M002194)](tianyi/models/wan21_i2v_14b_480p/) | [infer.py](tianyi/models/wan21_i2v_14b_480p/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.767572 |
| [Wan2.1 I2V 14B 720P Diffusers (M002196)](tianyi/models/wan21_i2v_14b_720p/) | [infer.py](tianyi/models/wan21_i2v_14b_720p/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7830360994536399 |
| [Wan2.1 Native T2V 1.3B (M002197)](tianyi/models/wan21_native_t2v_1_3b/) | [infer.py](tianyi/models/wan21_native_t2v_1_3b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.710797 |
| [Wan2.1 T2V 1.3B Diffusers (M002198)](tianyi/models/wan21_t2v_1_3b/) | [infer.py](tianyi/models/wan21_t2v_1_3b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.766279 |
| [Wan2.1 T2V 14B (LightX2V) (M002199)](tianyi/models/wan21_lightx2v_t2v_14b/) | [infer.py](tianyi/models/wan21_lightx2v_t2v_14b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.697180 |
| [Wan2.1 VACE 1.3B Diffusers (M002202)](tianyi/models/wan21_vace_1_3b/) | [infer.py](tianyi/models/wan21_vace_1_3b/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.724739 |
| [Wan2.1 VACE 14B Diffusers (M002204)](tianyi/models/wan21_vace_14b/) | [infer.py](tianyi/models/wan21_vace_14b/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7806943015330547 |
| [Wan2.2 T2V A14B Diffusers (M002210)](tianyi/models/wan22_t2v_a14b/) | [infer.py](tianyi/models/wan22_t2v_a14b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.706125 |
| [Wan2.2 TI2V 5B Diffusers (M002212)](tianyi/models/wan22_ti2v_5b/) | [infer.py](tianyi/models/wan22_ti2v_5b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.620395 |
| [AnimateLCM (M002214)](tianyi/models/animate_lcm/) | [infer.py](tianyi/models/animate_lcm/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.709262 |
| [Qwen Edit 2511 Anything to Real Characters (M002222)](tianyi/models/qwen_edit_2511_real_characters/) | [infer.py](tianyi/models/qwen_edit_2511_real_characters/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.758 |
| [FLUX.2 Klein Anything to Real Characters (M002223)](tianyi/models/klein_real_characters/) | [infer.py](tianyi/models/klein_real_characters/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.778 |
| [Würstchen (M002225)](tianyi/models/wuerstchen/) | [infer.py](tianyi/models/wuerstchen/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5625 |
| [Würstchen Prior (M002226)](tianyi/models/wuerstchen_prior/) | [infer.py](tianyi/models/wuerstchen_prior/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.63125 |
| [AbyssOrangeMix2 (M002227)](tianyi/models/abyss_orange_mix_2/) | [infer.py](tianyi/models/abyss_orange_mix_2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.687500 |
| [OrangeMixs AOM3A1B (M002229)](tianyi/models/orange_mixs_aom3a1b/) | [infer.py](tianyi/models/orange_mixs_aom3a1b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.575 |
| [AnimateDiff SDXL Motion Adapter Beta (M002230)](tianyi/models/animatediff_motion_sdxl_beta/) | [infer.py](tianyi/models/animatediff_motion_sdxl_beta/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.588515 |
| [Analog Diffusion (M002231)](tianyi/models/analog_diffusion/) | [infer.py](tianyi/models/analog_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [Portrait+ (M002232)](tianyi/models/portrait_plus/) | [infer.py](tianyi/models/portrait_plus/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5499999999999999 |
| [Timeless Diffusion (M002233)](tianyi/models/timeless_diffusion/) | [infer.py](tianyi/models/timeless_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5499999999999999 |
| [WavyFusion (M002234)](tianyi/models/wavyfusion/) | [infer.py](tianyi/models/wavyfusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.66875 |
| [whywexist111/whywexist111-buterfiles-32 (M002240)](tianyi/models/whywexist111_butterflies_32/) | [infer.py](tianyi/models/whywexist111_butterflies_32/infer.py) | [evaluate.py · Butterfly Clean-FID](evaluation/butterfly/evaluate.py) | 365.1672497245498 |
| [wikeeyang Flux2-Klein-9B-True-V1 (M002242)](tianyi/models/flux2_klein_9b_true_v1/) | [infer.py](tianyi/models/flux2_klein_9b_true_v1/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.782 |
| [ChilloutMix (windwhinny) (M002250)](tianyi/models/chilloutmix_windwhinny/) | [infer.py](tianyi/models/chilloutmix_windwhinny/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [LTXV 0.9.7 Distilled Q4_K_M (M002254)](tianyi/models/ltxv_097_distilled_q4_k_m/) | [infer.py](tianyi/models/ltxv_097_distilled_q4_k_m/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.812328048823798 |
| [SRKay Man (M002263)](tianyi/models/srkay_man/) | [infer.py](tianyi/models/srkay_man/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.51875 |
| [Gf_style (M002266)](tianyi/models/gf_style/) | [infer.py](tianyi/models/gf_style/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [HXHY Realistic Kontext LoRA (M002269)](tianyi/models/hxhy_realistic_kontext_lora/) | [infer.py](tianyi/models/hxhy_realistic_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.574 |
| [Xinsir SDXL Depth ControlNet (M002275)](tianyi/models/xinsir_depth_sdxl/) | [infer.py](tianyi/models/xinsir_depth_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7 |
| [Xinsir SDXL Scribble ControlNet (M002277)](tianyi/models/xinsir_scribble_sdxl/) | [infer.py](tianyi/models/xinsir_scribble_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.44375 |
| [Xinsir SDXL Tile ControlNet (M002278)](tianyi/models/xinsir_tile_sdxl/) | [infer.py](tianyi/models/xinsir_tile_sdxl/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.5375 |
| [XLabs FLUX ControlNet Canny (M002280)](tianyi/models/xlabs_flux_controlnet_canny/) | [infer.py](tianyi/models/xlabs_flux_controlnet_canny/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6125 |
| [XLabs FLUX ControlNet Canny v3 (M002281)](tianyi/models/xlabs_flux_controlnet_canny_v3/) | [infer.py](tianyi/models/xlabs_flux_controlnet_canny_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [XLabs FLUX ControlNet Canny v2 (M002282)](tianyi/models/xlabs_flux_controlnet_canny_v2/) | [infer.py](tianyi/models/xlabs_flux_controlnet_canny_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.4625 |
| [XLabs FLUX ControlNet Depth v3 (M002283)](tianyi/models/xlabs_flux_controlnet_depth_v3/) | [infer.py](tianyi/models/xlabs_flux_controlnet_depth_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.83125 |
| [XLabs FLUX ControlNet HED v3 (M002284)](tianyi/models/xlabs_flux_controlnet_hed_v3/) | [infer.py](tianyi/models/xlabs_flux_controlnet_hed_v3/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.56875 |
| [XLabs FLUX IP-Adapter (M002286)](tianyi/models/xlabs_flux_ip_adapter/) | [infer.py](tianyi/models/xlabs_flux_ip_adapter/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.35 |
| [XLabs FLUX IP-Adapter v2 (M002287)](tianyi/models/xlabs_flux_ip_adapter_v2/) | [infer.py](tianyi/models/xlabs_flux_ip_adapter_v2/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.16875 |
| [XLabs FLUX Realism LoRA (M002289)](tianyi/models/xlabs_flux_realism_lora/) | [infer.py](tianyi/models/xlabs_flux_realism_lora/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7875 |
| [LLaVA Llama 3 8B v1.1 (M002291)](tianyi/models/llava_llama3_8b_v11/) | [infer.py](tianyi/models/llava_llama3_8b_v11/infer.py) | [evaluate.py · COCO25 CIDEr-D](evaluation/coco_caption/evaluate.py) | 0.843775 |
| [TryOn7 Kontext LoRA (M002293)](tianyi/models/tryon7_kontext_lora/) | [infer.py](tianyi/models/tryon7_kontext_lora/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.662 |
| [Yahoo photo background generation (M002297)](tianyi/models/yahoo_photo_background/) | [infer.py](tianyi/models/yahoo_photo_background/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.486 |
| [Qwen Edit 2509 Multiple Characters (M002298)](tianyi/models/qwen_edit_multiple_characters/) | [infer.py](tianyi/models/qwen_edit_multiple_characters/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.722 |
| [Anime Pencil Diffusion (M002299)](tianyi/models/anime_pencil_diffusion/) | [infer.py](tianyi/models/anime_pencil_diffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.6499999999999999 |
| [epiCPhotoGasm (M002310)](tianyi/models/epic_photogasm/) | [infer.py](tianyi/models/epic_photogasm/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.76875 |
| [Clandestine XL 1.0 (M002311)](tianyi/models/clandestine_xl_1_0/) | [infer.py](tianyi/models/clandestine_xl_1_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.59375 |
| [Holodayo XL 2.1 (M002312)](tianyi/models/holodayo_xl_2_1/) | [infer.py](tianyi/models/holodayo_xl_2_1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.70625 |
| [Kivotos XL 2.0 (M002313)](tianyi/models/kivotos_xl_2_0/) | [infer.py](tianyi/models/kivotos_xl_2_0/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.675 |
| [Yulet1de HentaiDiffusion (M002317)](tianyi/models/yulet1de_hentaidiffusion/) | [infer.py](tianyi/models/yulet1de_hentaidiffusion/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.7375 |
| [Zack3D Kinky v1 (M002320)](tianyi/models/zack3d_kinky_v1/) | [infer.py](tianyi/models/zack3d_kinky_v1/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.73125 |
| [Zai CogVideoX-2B (M002321)](tianyi/models/zai_cogvideox_2b/) | [infer.py](tianyi/models/zai_cogvideox_2b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.698462 |
| [Zai CogVideoX-5B (M002322)](tianyi/models/zai_cogvideox_5b/) | [infer.py](tianyi/models/zai_cogvideox_5b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.638845 |
| [Zai CogVideoX-5B I2V (M002323)](tianyi/models/zai_cogvideox_5b_i2v/) | [infer.py](tianyi/models/zai_cogvideox_5b_i2v/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.8685817960260603 |
| [CogVideoX1.5-5B (M002324)](tianyi/models/zai_cogvideox_15_5b/) | [infer.py](tianyi/models/zai_cogvideox_15_5b/infer.py) | [evaluate.py · VBench T2V](evaluation/vbench_t2v/evaluate.py) | 0.566706 |
| [CogVideoX1.5-5B I2V (M002325)](tianyi/models/zai_cogvideox_15_5b_i2v/) | [infer.py](tianyi/models/zai_cogvideox_15_5b_i2v/infer.py) | [evaluate.py · VBench I2V](evaluation/vbench_i2v/evaluate.py) | 0.7799619103081867 |
| [CogView4 6B (M002327)](tianyi/models/cogview4_6b/) | [infer.py](tianyi/models/cogview4_6b/infer.py) | [evaluate.py · GenEval100](evaluation/geneval/evaluate.py) | 0.9 |
| [Qwen 2511 Lighting Remap (M002345)](tianyi/models/qwen_lighting_remap/) | [infer.py](tianyi/models/qwen_lighting_remap/infer.py) | [evaluate.py · ImgEdit50](evaluation/imgedit/evaluate.py) | 0.662 |

## Inference

From the repository root inside the A100 inference image:

```bash
python3 -m tianyi.models.highrise_mix.infer --prompt 'a photo of a bench' --seed 42 --output outputs/highrise_mix/bench.png
```

On an NVIDIA Docker host, [run.sh](tianyi/models/highrise_mix/run.sh) builds the image on first use and runs the same Python entry point.

## Evaluation

Run the complete 100-prompt benchmark and compute the GenEval score:

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix
```

The evaluator prepares the frozen prompts and seeds, calls the model's inference entry point, then scores the images with the official GenEval detector. Results are written to `outputs/highrise_mix/geneval100/`. [Evaluation protocol](evaluation/geneval/README.md)

[Docker images](dockerfiles/) · [A100 model inventory](docs/a100/models.csv)
