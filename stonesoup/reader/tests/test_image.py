import datetime

import pytest
import numpy as np
from PIL import Image

from ...reader.image import (
    SingleImageFileReader,
    MultipleImageFileReader,
)


@pytest.fixture()
def img_gt_filename(tmpdir):
    img_filename = tmpdir.join("test.png")
    imarray = np.random.rand(100, 100, 3) * 255
    im = Image.fromarray(imarray.astype("uint8")).convert("RGB")
    im.save(img_filename.strpath)
    return img_filename


@pytest.fixture()
def multiple_img_gt_directory(tmpdir):
    filenames = ["image_03.png", "image_01.png", "image_02.png"]
    images = {}

    for i, filename in enumerate(filenames):
        imarray = np.full((100, 100, 3), i * 50, dtype=np.uint8)
        im = Image.fromarray(imarray).convert("RGB")
        filepath = tmpdir.join(filename)
        im.save(filepath.strpath)
        images[filename] = np.array(im)

    return tmpdir, images


def test_single_image_file_reader(img_gt_filename):
    reader = SingleImageFileReader(img_gt_filename.strpath)

    for timestamp, frame in reader:
        im = Image.open(img_gt_filename.strpath)
        img = np.array(im)
        assert timestamp is None
        assert np.array_equal(frame.pixels, img)


def test_multiple_image_file_reader(multiple_img_gt_directory):
    directory, images = multiple_img_gt_directory

    reader = MultipleImageFileReader(directory.strpath)

    frames = list(reader)

    # Check that all images are read in sorted filename order.
    expected_filenames = sorted(images.keys())
    assert len(frames) == len(expected_filenames)

    for (timestamp, frame, filepath), filename in zip(
        frames, expected_filenames
    ):
        assert filepath.name == filename
        assert timestamp is not None
        assert np.array_equal(frame.pixels, images[filename])


def test_multiple_image_file_reader_timestamps(multiple_img_gt_directory):
    directory, _ = multiple_img_gt_directory

    start_time = datetime.datetime(2025, 1, 1, 12, 0, 0)
    time_step = datetime.timedelta(seconds=2)

    reader = MultipleImageFileReader(
        directory.strpath,
        start_time=start_time,
        time_step=time_step,
    )

    frames = list(reader)

    expected_timestamps = [
        start_time + i * time_step for i in range(3)
    ]

    assert [timestamp for timestamp, _, _ in frames] == expected_timestamps


def test_multiple_image_file_reader_modification_times(
    multiple_img_gt_directory,
):
    directory, _ = multiple_img_gt_directory

    reader = MultipleImageFileReader(directory.strpath)

    frames = list(reader)

    for timestamp, _, filepath in frames:
        expected_timestamp = datetime.datetime.fromtimestamp(
            filepath.stat().st_mtime
        )
        assert timestamp == expected_timestamp
