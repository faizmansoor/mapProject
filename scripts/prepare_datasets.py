#!/usr/bin/env python3
"""Prepare Cluster D grayscale PGM datasets by upscaling a real reference photo."""

import argparse
from pathlib import Path
from PIL import Image

SIZE_MAP = {
    "0.0625MP": (250, 250),
    "0.25MP": (500, 500),
    "0.5MP": (707, 707),
    "1MP": (1000, 1000),
    "2MP": (1414, 1414),
    "4MP": (2000, 2000),
    "8MP": (2828, 2828),
    "16MP": (4000, 4000),
    "36MP": (6000, 6000),
    "100MP": (10000, 10000),
}


def find_default_source(project_root: Path) -> Path:
    candidates = [
        project_root / "data" / "source_5.3.01.pgm",
        project_root.parent / "Multicore_2d_convolution_team_13" / "pgm" / "5.3.01.pgm",
        project_root.parent / "Multicore_2d_convolution_team_13" / "pgm" / "5.2.08.pgm",
        project_root.parent / "Domain_Decomposed_Image_Filtering_with_MPI_team_14" / "images" / "input.jpg",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not find a source image. Pass --source <image_path>.")


def main():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Generate Cluster D PGM image sizes.")
    parser.add_argument("--source", type=Path, default=None, help="Source image path")
    parser.add_argument("--out-dir", type=Path, default=project_root / "data")
    parser.add_argument(
        "--sizes",
        type=str,
        default="0.0625MP,0.25MP,0.5MP,1MP,4MP,16MP,36MP,100MP",
        help="Comma-separated sizes from: " + ",".join(SIZE_MAP.keys()),
    )
    args = parser.parse_args()

    src_path = args.source if args.source else find_default_source(project_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using source image: {src_path}")
    img = Image.open(src_path).convert("L")

    requested = [s.strip() for s in args.sizes.split(",") if s.strip()]
    for label in requested:
        if label not in SIZE_MAP:
            raise ValueError(f"Unknown size '{label}'. Valid: {list(SIZE_MAP.keys())}")
        w, h = SIZE_MAP[label]
        out_path = args.out_dir / f"img_{label}.pgm"
        if out_path.exists():
            print(f"[skip] {out_path} already exists")
            continue
        resized = img.resize((w, h), Image.Resampling.LANCZOS)
        resized.save(out_path)
        print(f"[ok]   {out_path} ({w}x{h}, {out_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
