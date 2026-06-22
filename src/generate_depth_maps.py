"""Generate Depth Anything V2 maps and attach them to the metadata CSV."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


DEPTH_ANYTHING_REPO = "https://github.com/DepthAnything/Depth-Anything-V2.git"
SMALL_CHECKPOINT_URL = (
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/"
    "depth_anything_v2_vits.pth"
)


def setup_depth_anything(repo_dir: Path, checkpoint: Path) -> None:
    """Clone Depth Anything V2 and download the small checkpoint when missing."""
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", DEPTH_ANYTHING_REPO, str(repo_dir)],
            check=True,
        )

    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(SMALL_CHECKPOINT_URL, checkpoint)


def load_model(repo_dir: Path, checkpoint: Path, device: torch.device):
    """Load the Depth Anything V2 small model."""
    sys.path.insert(0, str(repo_dir))
    from depth_anything_v2.dpt import DepthAnythingV2

    model_config = {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    }
    model = DepthAnythingV2(**model_config)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def output_name(image_path: str, row_index: int) -> str:
    """Create a stable depth filename while avoiding basename collisions."""
    stem = Path(image_path).stem
    digest = hashlib.sha1(image_path.encode("utf-8")).hexdigest()[:10]
    return f"{row_index:06d}_{stem}_{digest}.npy"


def generate_depth_maps(
    metadata: Path,
    output_metadata: Path,
    output_dir: Path,
    repo_dir: Path,
    checkpoint: Path,
    resize: tuple[int, int],
    setup: bool,
) -> None:
    if setup:
        setup_depth_anything(repo_dir, checkpoint)

    df = pd.read_csv(metadata)
    required = {"image_path", "weight", "view", "gender"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_metadata.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(repo_dir, checkpoint, device)

    depth_paths: list[str | None] = []
    for row_index, row in tqdm(df.reset_index(drop=True).iterrows(), total=len(df)):
        image_path = row["image_path"]
        try:
            image = np.array(Image.open(image_path).convert("RGB"))
            with torch.no_grad():
                depth = model.infer_image(image)

            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
            depth = (depth * 255).astype(np.uint8)
            depth = np.array(Image.fromarray(depth).resize(resize))

            save_path = output_dir / output_name(image_path, row_index)
            np.save(save_path, depth)
            depth_paths.append(str(save_path))
        except Exception as exc:  # noqa: BLE001 - keep batch generation moving.
            print(f"Failed on {image_path}: {exc}")
            depth_paths.append(None)

    df["depth_path"] = depth_paths
    clean_df = df.dropna(subset=["depth_path"]).copy()
    clean_df.to_csv(output_metadata, index=False)

    print(f"Input samples: {len(df)}")
    print(f"Valid depth samples: {len(clean_df)}")
    print(f"Saved metadata: {output_metadata}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate depth maps for cattle RGB images.")
    parser.add_argument("--metadata", required=True, type=Path, help="Input metadata CSV.")
    parser.add_argument("--output-metadata", required=True, type=Path, help="CSV with a depth_path column.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for generated .npy depth maps.")
    parser.add_argument("--repo-dir", default=Path("Depth-Anything-V2"), type=Path, help="Depth Anything V2 repo path.")
    parser.add_argument(
        "--checkpoint",
        default=Path("checkpoints/depth_anything_v2_vits.pth"),
        type=Path,
        help="Depth Anything V2 small checkpoint path.",
    )
    parser.add_argument("--resize", default=200, type=int, help="Saved depth map square size.")
    parser.add_argument("--setup", action="store_true", help="Clone repo and download checkpoint if missing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_depth_maps(
        metadata=args.metadata,
        output_metadata=args.output_metadata,
        output_dir=args.output_dir,
        repo_dir=args.repo_dir,
        checkpoint=args.checkpoint,
        resize=(args.resize, args.resize),
        setup=args.setup,
    )


if __name__ == "__main__":
    main()
