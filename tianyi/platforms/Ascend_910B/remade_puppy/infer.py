"""Generate a Remade Puppy video on Ascend 910B."""

from tianyi.models.remade_puppy.infer import add_trigger
from tianyi.platforms.Ascend_910B.remade_wan import generate_video

if __name__ == "__main__":
    generate_video("remade_puppy", __doc__, format_prompt=add_trigger)
