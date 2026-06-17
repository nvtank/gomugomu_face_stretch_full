import argparse

from src.app import GumGumApp
from src.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Gum-Gum Face Stretch webcam effect")
    parser.add_argument("--camera", type=int, default=0, help="Camera index, usually 0")
    parser.add_argument("--no-warp", action="store_true", help="Disable face pixel deformation")
    parser.add_argument("--no-debug", action="store_true", help="Hide debug overlay at start")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror webcam")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config(
        camera_index=args.camera,
        enable_face_warp=not args.no_warp,
        debug=not args.no_debug,
        mirror=not args.no_mirror,
    )
    app = GumGumApp(config)
    app.run()


if __name__ == "__main__":
    main()
