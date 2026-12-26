"""Run ImgEdit generation and Judge scoring on one Ascend 910B."""

from evaluation.imgedit.evaluate import main

JUDGE_451 = {
    "bullerwins_kontext_gguf",
    "flux1_kontext_dev_fp8",
    "fuse_it_kontext_lora",
    "realism_detailer_kontext_lora",
    "kontext_make_person_real",
    "kontext_jpeg_compression_fix",
    "youtube_thumbnails_kontext_lora",
    "kontext_hires",
    "wojak_kontext_lora",
    "plushie_kontext_lora",
    "glass_prism_kontext_lora",
    "controlnet_seg_room",
    "sd15_brightness_controlnet",
    "eimis_anime_diffusion_img2img",
    "lcm_lora_sd15",
    "controlnet_sd15_tile",
    "controlnet_sd15_inpaint",
    "controlnet_sd15_instructpix2pix",
    "dreamshaper_8_inpainting",
    "benjamin_paine_sd15_inpainting",
    "benjamin_paine_sd15_img2img",
    "panelpainter",
    "joyfox_qwen_meitu",
    "qwen_image_edit_2511_sdnq",
    "calcuis_qwen_image_edit_gguf",
    "qwen_light_migration",
    "qwen_image_edit_2509_fusion",
    "qwen_image_edit_causal",
    "firered_image_edit_1_1",
    "firered_image_edit_1",
    "qwen_2511_style_transfer",
    "qwen_edit_2511_lightning_4step",
    "qwen_edit_2511_multiple_angles",
    "qwen_face_to_portrait",
    "qwen_edit_inscene",
    "qwen_white_film_to_material",
    "qwen_edit_light_restoration",
    "qwen_edit_next_scene",
    "qwen_edit_2509_photous",
    "qwen_edit_inscene_2509",
}

if __name__ == "__main__":
    main(ascend=True, judge_451=JUDGE_451)
