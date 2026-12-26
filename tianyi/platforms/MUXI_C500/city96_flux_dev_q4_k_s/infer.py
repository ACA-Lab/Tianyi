"""Generate images with City96 FLUX.1 Dev Q4_K_S on MetaX C500."""

from tianyi.models.city96_flux_dev_q4_k_s.infer import main

if __name__ == "__main__":
    main(extra_server_args=("--disable-cuda-malloc",))
