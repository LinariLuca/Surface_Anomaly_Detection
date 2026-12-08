"""python -m surface_anomaly train | evaluate | inspect IMAGE --texture T | gui"""

import argparse

from .synth import TEXTURES


def main():
    parser = argparse.ArgumentParser(prog="surface_anomaly")
    parser.add_argument("command", choices=["train", "evaluate", "inspect", "gui"])
    parser.add_argument("image", nargs="?", help="image file to inspect (inspect only)")
    parser.add_argument("--texture", choices=TEXTURES, help="train: only this surface; inspect: which surface it is")
    parser.add_argument("--out", default="inspection.png", help="inspect: where to save the picture")
    args = parser.parse_args()
    if args.command == "train":
        from .train import train_texture
        for texture in ([args.texture] if args.texture else TEXTURES):
            train_texture(texture)
    elif args.command == "evaluate":
        from .evaluate import run_all
        run_all()
    elif args.command == "inspect":
        if not (args.image and args.texture):
            parser.error("inspect needs an image file and --texture")
        from .detect import inspect_file
        print(inspect_file(args.image, args.texture, args.out))
    else:
        from .gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()
