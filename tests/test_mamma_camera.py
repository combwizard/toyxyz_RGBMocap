"""MAMMA camera estimate: which frames it reads the room from. No model or GPU is needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from mocap import mamma_camera as camera
from mocap.image_io import write_image


class FrameTests(unittest.TestCase):
    def test_opening_frames_when_the_room_is_visible(self):
        self.assertEqual(camera.background_frames(360, 0, lambda f: .8), [0, 60, 90])
        self.assertEqual(camera.background_frames(360, 20, lambda f: .8), [20, 60, 90])
        self.assertEqual(camera.background_frames(45, 0, lambda f: .8), [0, 44])

    def test_someone_close_to_a_camera_at_an_opening_frame(self):
        share = lambda f: 0. if 70 <= f <= 110 else .5+f/1000
        self.assertEqual(camera.background_frames(360, 0, share), [290, 320, 350])

    def test_two_frames_are_enough(self):
        share = lambda f: .6 if f in (0, 200, 210) else 0.
        self.assertEqual(camera.background_frames(360, 0, share), [0, 200])

    def test_no_room_anywhere_keeps_the_opening(self):
        self.assertEqual(camera.background_frames(360, 0, lambda f: .1), [0, 60, 90])


class BackgroundTests(unittest.TestCase):
    def test_padded_boxes_from_every_persons_mask(self):
        with TemporaryDirectory() as folder:
            work = Path(folder); masks = work/'clean-masks/motion/front/masks'; masks.mkdir(parents=True)
            for person, (x, y) in enumerate([(100, 100), (0, 180)], 1):
                mask = np.zeros((200, 400), np.uint8); mask[y:y+20, x:x+10] = 255
                self.assertTrue(write_image(str(masks/f'mask_0007_{person:02}.png'), mask))
            boxes = camera.people_boxes(work, 'front', 7, (200, 400))
            self.assertEqual(sorted(tuple(map(int, b)) for b in boxes), [(0, 162, 28, 200), (82, 82, 128, 138)])
            self.assertAlmostEqual(camera.background_share(boxes, (200, 400)), 1-(28*38+46*56)/80000)
            self.assertEqual(camera.people_boxes(work, 'front', 8, (200, 400)), [])


if __name__ == '__main__':
    unittest.main()
