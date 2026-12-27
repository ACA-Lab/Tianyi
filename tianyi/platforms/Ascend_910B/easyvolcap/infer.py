"""Render a held-out DTU view with EasyVolcap ENeRFi on Ascend 910B."""

from tianyi.models.easyvolcap.infer import main

if __name__ == "__main__":
    main(render_command=["-m", "tianyi.platforms.Ascend_910B.easyvolcap.render"])
