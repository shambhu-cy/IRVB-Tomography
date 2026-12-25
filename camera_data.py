"""Load and background-correct headerless IRVB camera CSV frames."""

from pathlib import Path
import re

import numpy as np
import pandas as pd


def load_camera_frames(folder, *, frame_shape=(128, 160), background_count=5):
    """Return ordered filenames, the background image, and corrected frames.

    The first `background_count` frames in numeric suffix order define the
    background. Corrected frames include the background frames themselves.
    """
    if background_count < 1:
        raise ValueError("background_count must be at least 1")

    numbered = []
    for path in Path(folder).iterdir():
        if not path.is_file() or path.suffix != ".csv":
            continue
        match = re.search(r"_(\d+)\.csv$", path.name)
        if match is None:
            raise ValueError(f"{path.name}: expected a numeric suffix such as _1.csv")
        numbered.append((int(match[1]), path))
    paths = [path for _, path in sorted(numbered)]
    if len(paths) < background_count:
        raise ValueError(
            f"{folder}: need {background_count} background frames, found {len(paths)} CSV frames"
        )

    frames = []
    background = np.zeros(frame_shape)
    for i, path in enumerate(paths):
        frame = pd.read_csv(path, header=None, dtype=float).to_numpy()
        if frame.shape != frame_shape:
            raise ValueError(f"{path.name}: expected shape {frame_shape}, got {frame.shape}")
        if i < background_count:
            background += frame
        frames.append(frame)

    background /= background_count
    for i, frame in enumerate(frames):
        frames[i] = frame - background
    return [path.name for path in paths], background, frames
