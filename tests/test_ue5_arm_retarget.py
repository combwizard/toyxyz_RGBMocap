"""Anatomical regressions for the mannequin limb bake."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.ue5_reference import load_profiles
from mocap.ue5_retarget import (ARM, COLLAR_SETTLE, FINGERS, SOURCE_TO_UNREAL, _arm_targets, _apply, _elevation,
                                _palm, _unit, _world, retarget)


class MannequinArmTests(unittest.TestCase):
    def check_arm(self, side, sign):
        prefix = 'Left' if side == 'l' else 'Right'
        source_names = [prefix + part for part in ('Shoulder', 'Arm', 'ForeArm', 'Hand')]
        target_names = [part + '_' + side for part in ARM]
        source_names += [f'{prefix}Hand{digit}{segment}' for digit in FINGERS for segment in range(1, 4)]
        target_names += [f'{digit.lower()}_{segment:02}_{side}' for digit in FINGERS for segment in range(1, 4)]
        source = {name: index for index, name in enumerate(source_names)}
        target = {name: index for index, name in enumerate(target_names)}
        source_p = np.zeros((len(source), 3))
        target_p = np.zeros((len(target), 3))
        source_p[:4] = [(0, 0, 0), (10, 0, 0), (36, 0, 0), (61, 0, 0)]
        target_p[:4] = [(0, 0, 0), (12, 0, 0), (30, 0, -24), (45, 18, -44)]
        for digit in range(5):
            first = 4 + digit * 3
            for segment in range(3):
                spread = 4. - digit * 1.6
                source_p[first + segment] = source_p[3] + [8 + 3*segment, spread, 0]
                target_p[first + segment] = target_p[3] + [6 + 2*segment, 0, spread]
        source_p[:, 0] *= sign
        target_p[:, 0] *= sign
        base_r = np.broadcast_to(np.eye(3), (len(target), 3, 3))
        motion = np.broadcast_to(np.eye(3), (2, len(source), 3, 3)).copy()
        posed = np.stack((source_p, source_p))
        motion[1, 2] = Rotation.from_rotvec([0., 0., sign * 1.2]).as_matrix()
        motion[1, 3] = Rotation.from_euler('xyz', [0.9, 0.35, sign * 1.2]).as_matrix()
        posed[:, 3] = posed[:, 2] + _apply(motion[:, 2], source_p[3]-source_p[2])
        tips = np.broadcast_to((sign * 2., 0.5, -0.5), source_p.shape)
        for digit in range(5):
            start = 4 + digit * 3
            posed[:, start] = posed[:, 3] + _apply(motion[:, 3], source_p[start] - source_p[3])
            for segment in range(3):
                bone = start + segment
                motion[:, bone] = motion[:, 3]
                bend = Rotation.from_rotvec([0., sign * (0.3 + digit * .12) * (segment+1), 0.]).as_matrix()
                motion[1, bone] = motion[1, 3] @ bend
                if segment < 2:
                    posed[:, bone + 1] = posed[:, bone] + _apply(motion[:, bone], source_p[bone+1]-source_p[bone])
        result = _arm_targets(source, target, source_p, posed, target_p, base_r, motion, tips, prefix, side)
        np.testing.assert_allclose(_unit(_apply(result[2], target_p[3]-target_p[2])),
                                   _unit(posed[:, 3]-posed[:, 2]), atol=1e-7)
        anchors = (7, 10, 16)
        np.testing.assert_allclose(result[3] @ _palm(target_p, 3, anchors), _palm(posed, 3, anchors), atol=1e-7)
        for bone in (4, 5, 13, 14):
            np.testing.assert_allclose(_unit(_apply(result[bone], target_p[bone+1]-target_p[bone])),
                                       _unit(posed[:, bone+1]-posed[:, bone]), atol=1e-7)
        for last in (6, 9, 18):
            np.testing.assert_allclose(_unit(_apply(result[last], (sign, 0., 0.))),
                                       _unit(_apply(motion[:, last], tips[last])), atol=1e-7)
        self.assertTrue(all(np.isfinite(matrix).all() for matrix in result.values()))

    def test_left_bent_and_extended_arm_and_fingers(self):
        self.check_arm('l', 1.)

    def test_right_bent_and_extended_arm_and_fingers(self):
        self.check_arm('r', -1.)


class MannequinCollarTests(unittest.TestCase):
    """The source is a T-pose whose collars rise 20 degrees, as on SMPL bodies."""
    raised = {'Left': 20., 'Right': 24.}

    def bake(self, profile, collar_lift=(0., 0.), chest=np.eye(3), arm_drop=0.):
        target = load_profiles()[profile]
        stock, _ = _world(target)
        tk = target.indices
        mapping = {'Hips':'pelvis', 'Spine':'spine_01', 'Spine1':'spine_03', 'Spine2':'spine_05',
                   'Neck':'neck_01', 'Head':'head'}
        for prefix, side in (('Left', 'l'), ('Right', 'r')):
            mapping.update({prefix+s:b+'_'+side for s, b in zip(
                ('Shoulder', 'Arm', 'ForeArm', 'Hand', 'UpLeg', 'Leg', 'Foot', 'ToeBase'),
                (*ARM, 'thigh', 'calf', 'foot', 'ball'))})
        names = tuple(mapping)
        sk = {name:i for i, name in enumerate(names)}
        rest = stock[[tk[bone] for bone in mapping.values()]].copy()
        pose = rest.copy()
        pivot = rest[sk['Spine2']]
        rotations = np.broadcast_to(np.eye(3), (len(names), 3, 3)).copy()
        # Build in Unreal axes; the positive rotation sense differs per side.
        for (prefix, side), lift in zip((('Left', 'l'), ('Right', 'r')), collar_lift):
            chain = [sk[prefix+part] for part in ('Shoulder', 'Arm', 'ForeArm', 'Hand')]
            lengths = np.linalg.norm(np.diff(rest[chain], axis=0), axis=-1)
            outward = np.sign(rest[chain[1], 0] - rest[chain[0], 0])

            def ray(degrees):
                angle = np.radians(degrees)
                return np.array([outward*np.cos(angle), 0., np.sin(angle)])

            def turn(degrees):
                return Rotation.from_rotvec([0., -outward*np.radians(degrees), 0.]).as_matrix()

            for body, extra, drop in ((rest, 0., 0.), (pose, lift, arm_drop)):
                steps = [ray(self.raised[prefix]+extra), ray(-drop), ray(-drop)]
                for a, b, length, step in zip(chain, chain[1:], lengths, steps):
                    body[b] = body[a] + length*step
            for joint, degrees in zip(chain, (lift, -arm_drop, -arm_drop, -arm_drop)):
                rotations[joint] = chest @ turn(degrees)
            for joint in chain:
                pose[joint] = pivot + chest @ (pose[joint]-pivot)
        for name in ('Spine2', 'Neck', 'Head'):
            rotations[sk[name]] = chest
        to_source = SOURCE_TO_UNREAL.T
        local_p, local_r = retarget(
            names, rest @ to_source.T / 100., np.broadcast_to(np.eye(3), (len(names), 3, 3)),
            np.repeat(pose[None], 2, axis=0) @ to_source.T / 100.,
            np.repeat((to_source @ rotations @ to_source.T)[None], 2, axis=0), target)
        world_p, world_r = local_p.copy(), local_r.copy()
        for joint, parent in enumerate(target.parents):
            if parent >= 0:
                world_p[:, joint] = world_p[:, parent] + _apply(world_r[:, parent], local_p[:, joint])
                world_r[:, joint] = world_r[:, parent] @ local_r[:, joint]
        result = []
        for prefix, side in (('Left', 'l'), ('Right', 'r')):
            joints = [tk[bone+'_'+side] for bone in ARM]
            source = [sk[prefix+part] for part in ('Shoulder', 'Arm', 'ForeArm', 'Hand')]
            collar = (world_p[0, joints[1]] - world_p[0, joints[0]]) @ chest
            stock_collar = stock[joints[1]] - stock[joints[0]]
            stock_arm = stock[joints[2]] - stock[joints[1]]
            result.append((np.degrees(_elevation(collar)), np.degrees(_elevation(stock_collar)),
                           np.degrees(_elevation(stock_arm)),
                           _unit(np.diff(world_p[0, joints[1:]], axis=0)), _unit(np.diff(pose[source[1:]], axis=0))))
        return result

    def test_relaxed_collars_return_to_the_stock_slope(self):
        for profile in ('manny', 'quinn'):
            with self.subTest(profile=profile):
                for actual, stock, arm, _, _ in self.bake(profile):
                    self.assertAlmostEqual(actual, stock + COLLAR_SETTLE * -arm, places=4)
                for actual, stock, arm, _, _ in self.bake(profile, (COLLAR_SETTLE*-55.,)*2, arm_drop=55.):
                    self.assertAlmostEqual(actual, stock, delta=.3)

    def test_tracked_shrugs_survive_per_side(self):
        rested = self.bake('manny')
        moved = self.bake('manny', (18., -7.))
        for before, after, lift in zip(rested, moved, (18., -7.)):
            self.assertAlmostEqual(after[0] - before[0], lift, places=4)

    def test_correction_follows_the_chest_and_keeps_arm_directions(self):
        upright = self.bake('manny', (9., 4.), arm_drop=40.)
        chest = Rotation.from_euler('zyx', [70., 25., -30.], degrees=True).as_matrix()
        leaning = self.bake('manny', (9., 4.), chest, arm_drop=40.)
        for before, after in zip(upright, leaning):
            self.assertAlmostEqual(before[0], after[0], places=4)
            for result in (before, after):
                np.testing.assert_allclose(result[3], result[4], atol=1e-6)


class MannequinLegTests(unittest.TestCase):
    def test_bake_preserves_the_scaled_horizontal_ankle_spacing(self):
        target = load_profiles()['quinn']
        stock, _ = _world(target)
        mapping = {'Hips':'pelvis', 'Spine':'spine_01', 'Spine1':'spine_03', 'Spine2':'spine_05',
                   'Neck':'neck_01', 'Head':'head'}
        source_legs = ('UpLeg', 'Leg', 'Foot', 'ToeBase')
        target_legs = ('thigh', 'calf', 'foot', 'ball')
        for prefix, side in (('Left', 'l'), ('Right', 'r')):
            pairs = zip(('Shoulder', 'Arm', 'ForeArm', 'Hand', *source_legs),
                        (*ARM, *target_legs))
            mapping.update({prefix+source:bone+'_'+side for source, bone in pairs})
        source_indices = {name:i for i,name in enumerate(mapping)}
        stock_indices = target.indices
        rest = stock[[stock_indices[bone] for bone in mapping.values()]] @ SOURCE_TO_UNREAL / 100.
        left, right = source_indices['LeftFoot'], source_indices['RightFoot']
        ankle_span = rest[right] - rest[left]
        ankle_span[1] = 0.
        direction = _unit(ankle_span)
        rest[left:left+2] -= .06 * direction
        rest[right:right+2] += .06 * direction

        pose = np.repeat(rest[None], 2, axis=0)
        pose[[0, 1], :, 1] -= .12
        pose[:, [left, left+1, right, right+1], 1] += .12
        pose[1] += [.12, 0., .22]
        pose[1, right:right+2] += .04 * direction
        rest_rotation = np.broadcast_to(np.eye(3), (len(rest), 3, 3))
        rotations = np.broadcast_to(rest_rotation, (len(pose), *rest_rotation.shape))

        source_bone_sets = [[source_indices[prefix+name] for name in source_legs[:3]]
                            for prefix in ('Left', 'Right')]
        target_bone_sets = [[stock_indices[name+'_'+side] for name in target_legs[:3]]
                            for side in ('l', 'r')]
        source_span = np.linalg.norm(np.diff(rest[source_bone_sets] * 100., axis=1), axis=-1).sum(axis=1).mean()
        target_lengths = np.linalg.norm(np.diff(stock[target_bone_sets], axis=1), axis=-1)
        ratio = target_lengths.sum(axis=1).mean() / source_span
        expected = (pose[:, right] - pose[:, left]) @ SOURCE_TO_UNREAL * (100. * ratio)
        for in_place in (False, True):
            with self.subTest(in_place=in_place):
                local_p, local_r = retarget(tuple(mapping), rest, rest_rotation, pose, rotations,
                                            target, in_place=in_place)
                world_p, world_r = local_p.copy(), local_r.copy()
                for joint, parent in enumerate(target.parents):
                    if parent >= 0:
                        world_p[:, joint] = world_p[:, parent] + _apply(world_r[:, parent], local_p[:, joint])
                        world_r[:, joint] = world_r[:, parent] @ local_r[:, joint]
                actual = world_p[:, stock_indices['foot_r']] - world_p[:, stock_indices['foot_l']]
                np.testing.assert_allclose(actual[:, :2], expected[:, :2], atol=1e-5)
                lengths = np.linalg.norm(np.diff(world_p[:, target_bone_sets], axis=2), axis=-1)
                np.testing.assert_allclose(lengths, np.broadcast_to(target_lengths, lengths.shape), atol=1e-5)


if __name__ == '__main__':
    unittest.main()
