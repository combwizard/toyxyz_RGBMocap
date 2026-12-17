"""MAMMA fingers from HaMeR: boxes, camera fusion and cache reuse. No model or GPU is needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from mocap import mamma_hands as hands


def curled(degrees, cameras=2, n=40):
    """The same curl about one axis on every joint: (camera, n, side, 15, 3, 3)."""
    matrix = Rotation.from_euler('z', degrees, degrees=True).as_matrix()
    return np.broadcast_to(matrix, (cameras, n, 2, 15, 3, 3)).copy()


def angle(a, b):
    return np.degrees(np.arccos(np.clip((np.einsum('...ii->...', a.swapaxes(-1, -2)@b)-1)/2, -1, 1)))


class BoxTests(unittest.TestCase):
    parts = dict(left_hand=np.arange(4), right_hand=np.arange(4, 8))

    def test_square_box_around_each_hand_in_source_pixels(self):
        landmarks = np.zeros((1, 1, 8, 2))
        landmarks[0, 0, :4] = [[10, 20], [30, 20], [10, 30], [30, 30]]
        landmarks[0, 0, 4:] = [[50, 50], [60, 50], [50, 90], [60, 90]]
        boxes, weights = hands.hand_boxes(landmarks, np.full((1, 1, 8), .5), self.parts, np.array([2., 2.]))
        np.testing.assert_allclose(boxes[0, 0, 0], [40-30, 50-30, 40+30, 50+30])
        np.testing.assert_allclose(boxes[0, 0, 1], [110-60, 140-60, 110+60, 140+60])
        np.testing.assert_allclose(weights, 1)

    def test_visibility_weight_is_soft_and_bounded(self):
        weight = hands.visibility_weight([0, .03, .09, .15, 1])
        np.testing.assert_allclose(weight, [0, 0, .5, 1, 1], atol=1e-9)

    def test_boxes_without_enough_picture_are_not_read(self):
        boxes = np.array([[10, 10, 50, 50], [-39, 10, 1, 50], [200, 10, 240, 50], [10, 10, 11, 11], [np.nan]*4])
        np.testing.assert_array_equal(hands.usable(boxes, [100, 100]), [True, False, False, False, False])


class FusionTests(unittest.TestCase):
    def test_the_sharper_camera_decides(self):
        rotations = curled(80)
        rotations[1] = curled(20)[1]
        weights = np.ones((2, 40, 2))
        weights[1] = .05
        fused, share = hands.fuse(rotations, weights, curled(40)[0])
        self.assertLess(angle(fused, rotations[0]).max(), 6)
        np.testing.assert_allclose(np.linalg.det(fused), 1, atol=1e-9)
        self.assertGreater(share.min(), .95)

    def test_own_fingers_take_over_where_no_camera_sees_the_hand(self):
        own = curled(40)[0]
        weights = np.ones((2, 40, 2))
        weights[:, 20:, 0] = 0
        fused, share = hands.fuse(curled(90), weights, own)
        self.assertLess(angle(fused[30:, 0], own[30:, 0]).max(), 1e-3)
        self.assertEqual(share[30:, 0].max(), 0)
        self.assertGreater(share[:, 1].min(), .9)
        # The change from one to the other is spread over several frames.
        self.assertLess(angle(fused[1:, 0], fused[:-1, 0]).max(), 30)

    def test_one_blurred_frame_is_filled_from_its_neighbours(self):
        rotations, weights = curled(30), np.ones((2, 40, 2))
        rotations[:, 20] = curled(150)[:, 20]
        weights[:, 20] = 1e-3
        fused, _ = hands.fuse(rotations, weights, curled(30)[0])
        self.assertLess(angle(fused[20], rotations[0, 0]).max(), 1)

    def test_pose_keeps_body_and_stores_fingers_relative_to_the_mean_hand(self):
        rng = np.random.default_rng(3)
        pose = rng.normal(0, .2, (40, 165)).astype(np.float32)
        before = pose.copy()
        means = [np.full(45, .1), np.full(45, -.2)]
        result, share = hands.refine_pose(pose, means, curled(60), np.ones((2, 40, 2)))
        np.testing.assert_array_equal(pose, before)
        np.testing.assert_array_equal(result[:, :75], before[:, :75])
        self.assertEqual(result.dtype, pose.dtype)
        self.assertEqual(share.shape, (40, 2))
        for part, mean in zip(hands.FINGERS, means):
            absolute = Rotation.from_rotvec((result[:, part]+mean).reshape(-1, 3)).as_matrix()
            self.assertLess(angle(absolute, curled(60)[0, 0, 0, 0]).max(), 4)

    def test_unseen_hands_stay_bit_for_bit(self):
        pose = np.random.default_rng(4).normal(0, .2, (40, 165)).astype(np.float32)
        result, share = hands.refine_pose(pose, [np.zeros(45)]*2, curled(60), np.zeros((2, 40, 2)))
        np.testing.assert_array_equal(result, pose)
        self.assertEqual(share.max(), 0)


class SourceTests(unittest.TestCase):
    def job(self, **extra):
        return dict(start=1., clock_start=.5, frames=12, interpolation=None, inputs=[
            dict(id='b', path='b.mp4', metadata=dict(seek_offset=.25)),
            dict(id='a', path='a.mp4', metadata=dict(seek_offset=0.))], **extra)

    entries = [dict(id='a', path='work/a.mp4', size=[1920, 1080], original_size=[1920, 1080]),
               dict(id='b', path='work/b.mp4', size=[608, 1080], original_size=[1216, 2160])]

    def test_only_a_scaled_camera_is_read_from_its_original(self):
        a, b = hands.camera_sources(self.job(), self.entries)
        self.assertEqual((a['id'], a['path'], a['scale'], a['filter']), ('a', 'work/a.mp4', [1., 1.], ''))
        self.assertEqual((b['id'], b['path'], b['size'], b['scale']), ('b', 'b.mp4', [1216, 2160], [2., 2.]))
        self.assertIn('setpts=PTS-STARTPTS-1.250000000/TB', b['filter'])

    def test_interpolated_video_uses_the_prepared_clip(self):
        job = dict(self.job(), interpolation=dict(camera=1))
        self.assertEqual([row['path'] for row in hands.camera_sources(job, self.entries)], ['work/a.mp4', 'work/b.mp4'])


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        for name in ('model-data/smplx_512_body_parts.npz', 'landmarks/motion/a.npz', 'a.mp4'):
            (self.work/name).parent.mkdir(parents=True, exist_ok=True)
            (self.work/name).write_bytes(b'x')
        self.job = dict(start=0., clock_start=0., frames=6, inputs=[dict(id='a', path='a.mp4', metadata=dict(seek_offset=0.))])
        self.entries = [dict(id='a', path=str(self.work/'a.mp4'), size=[640, 480], original_size=[640, 480])]
        self.calls = 0
        self.rotations = curled(30, 1, 6)[:, :, None]

    def child(self, request, emit):
        self.calls += 1
        value = json.loads(Path(request).read_text(encoding='utf-8'))
        self.assertEqual((value['frames'], [row['id'] for row in value['cameras']]), (6, ['a']))
        np.savez(self.work/'hands/hands.npz', rotations=self.rotations, weights=np.ones((1, 6, 1, 2)))

    def prepare(self, models='one'):
        with patch('mocap.mamma_hands.run_child', self.child), \
                patch('mocap.flow_hamer.source_identity', return_value=models):
            return hands.prepare(self.job, self.work, self.entries, lambda *args, **values: None)

    def test_reused_until_an_input_changes(self):
        payload = self.prepare()
        self.assertEqual(self.prepare(), payload)
        self.assertEqual(self.calls, 1)
        self.prepare('two')
        self.assertEqual(self.calls, 2)
        (self.work/'landmarks/motion/a.npz').write_bytes(b'longer')
        self.prepare('two')
        self.assertEqual(self.calls, 3)
        payload.write_bytes(b'damaged')
        self.prepare('two')
        self.assertEqual(self.calls, 4)

    def test_invalid_rotations_are_refused_and_never_marked_complete(self):
        self.rotations = self.rotations*1.1
        with self.assertRaisesRegex(ValueError, 'finger rotations'):
            self.prepare()
        self.assertFalse((self.work/'hands/receipt.json').exists())


class OptionTests(unittest.TestCase):
    def test_setting_is_on_by_default_and_checked(self):
        self.assertTrue(hands.enabled({}))
        self.assertFalse(hands.enabled(dict(hamer=False)))
        with self.assertRaisesRegex(ValueError, 'on or off'):
            hands.enabled(dict(hamer=1))


if __name__ == '__main__':
    unittest.main()
