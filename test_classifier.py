from pathlib import Path

import cv2

from classifier import classify

IMAGES = Path(__file__).with_name('images')


def test_sample_leaves_are_classified_correctly():
    # the sample file names carry the true class
    expected = {'Rust': 'Corn-Common_rust', 'Early.B': 'Potato-Early_blight',
                'BS_Lab': 'Tomato-Bacterial_spot'}
    for marker, name in expected.items():
        [path] = [p for p in IMAGES.iterdir() if marker in p.name]
        assert classify(cv2.imread(str(path))) == name, path.name
