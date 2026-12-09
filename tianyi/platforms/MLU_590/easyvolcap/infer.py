"""Render an EasyVolcap DTU view on MLU590."""

from tianyi.models.easyvolcap.infer import main

if __name__ == "__main__":
    main(render_command=["-m", "tianyi.platforms.MLU_590.easyvolcap.render"])
