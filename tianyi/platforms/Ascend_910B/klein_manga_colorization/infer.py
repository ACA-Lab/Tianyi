from tianyi.models.klein_manga_colorization.infer import edit
from tianyi.platforms.Ascend_910B.klein import main_pair

if __name__ == "__main__":
    main_pair(
        "klein_manga_colorization",
        "Colorize a manga page using the second image as the color reference.",
        edit_fn=edit,
    )
