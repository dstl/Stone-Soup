import datetime
import matplotlib.image as mpimg
import numpy as np
from pathlib import Path

from ..base import Property
from ..buffered_generator import BufferedGenerator
from ..types.sensordata import ImageFrame
from .base import FrameReader
from .file import FileReader


class SingleImageFileReader(FileReader, FrameReader):
    """ImageFileReader
    A reader that reads a single image file from a given directory.
    """
    timestamp: datetime.datetime = Property(
        doc="Timestamp given to the returned frame",
        default=None)

    @BufferedGenerator.generator_method
    def frames_gen(self):
        img = mpimg.imread(self.path)*255
        frame = ImageFrame(img, self.timestamp)
        yield self.timestamp, frame


class MultipleImageFileReader(FileReader, FrameReader):
    """MultipleImageFileReader
    A reader that reads all matching image files from a given directory,
    yielding one frame per file in sorted filename order.
    """
    pattern: str = Property(
        doc="Glob pattern used to select images within the directory",
        default="*.png")
    start_time: datetime.datetime = Property(
        doc="Timestamp of the first frame. If None, each file's modification "
            "time is used instead.",
        default=None)
    time_step: datetime.timedelta = Property(
        doc="Time between consecutive frames (only used if start_time is set)",
        default=datetime.timedelta(seconds=1))

    @BufferedGenerator.generator_method
    def frames_gen(self):
        paths = sorted(Path(self.path).glob(self.pattern))
        for i, file_path in enumerate(paths):
            if self.start_time is not None:
                timestamp = self.start_time + i * self.time_step
            else:
                timestamp = datetime.datetime.fromtimestamp(
                    file_path.stat().st_mtime)

            img = mpimg.imread(file_path)
            if np.issubdtype(img.dtype, np.floating):
                img = img * 255  # PNGs load as floats in [0, 1]
            frame = ImageFrame(img, timestamp, file_path.name)
            yield timestamp, frame
