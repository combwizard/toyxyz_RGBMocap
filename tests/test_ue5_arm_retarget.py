"""Anatomical regressions for the mannequin limb bake."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.ue5_reference import load_profiles
from mocap.ue5_retarget import (ARM, COLLAR_SETTLE, FINGER_WIDTH, FINGERS, SOURCE_TO_UNREAL, _arm_targets, _apply, _elevation,
                                _level_toes, _palm, _unit, _world, retarget)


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
                spread = 5. - digit * 2.2  # Wider than FINGER_WIDTH, so nothing is pushed apart.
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


class MannequinFingerTests(unittest.TestCase):
    """The source is the stock hand itself, so any change in the result is the retarget's."""

    def bake(self, profile, side, curl, roll=None, lean=None):
        """Curl, roll (per finger and joint) and lean towards the index finger, in degrees."""
        rig = load_profiles()[profile]
        rest, rest_r = _world(rig)
        target = rig.indices
        prefix = 'Left' if side == 'l' else 'Right'
        mapping = {prefix + part: bone + '_' + side for part, bone in zip(('Shoulder', 'Arm', 'ForeArm', 'Hand'), ARM)}
        mapping.update({f'{prefix}Hand{digit}{k}': f'{digit.lower()}_{k:02}_{side}'
                        for digit in FINGERS for k in range(1, 4)})
        source = {name: index for index, name in enumerate(mapping)}
        source_rest = rest[[target[bone] for bone in mapping.values()]]
        motion = np.broadcast_to(np.eye(3), (len(curl), len(source), 3, 3)).copy()
        points = np.broadcast_to(source_rest, (len(curl), *source_rest.shape)).copy()
        tips = np.zeros_like(source_rest)
        palm = _palm(source_rest, 3, tuple(source[f'{prefix}Hand{digit}1'] for digit in ('Index', 'Middle', 'Pinky')))
        sign = np.sign(_unit(source_rest[source[prefix + 'HandMiddle2']] - source_rest[source[prefix + 'HandMiddle1']])
                       @ palm[:, 2])
        for digit in FINGERS:
            joints = [source[f'{prefix}Hand{digit}{k}'] for k in range(1, 4)]
            tip = rest_r[target[f'{digit.lower()}_03_{side}'], :, 0].copy()
            tip *= np.sign(tip @ (source_rest[joints[2]] - source_rest[joints[1]]))
            tips[joints[2]] = 2. * tip
            segments = [*np.diff(source_rest[joints], axis=0), tips[joints[2]]]
            parent = motion[:, 3]
            for k, joint in enumerate(joints):
                bend = Rotation.from_rotvec(np.outer(np.radians(curl) * -sign, palm[:, 1])).as_matrix()
                twist = Rotation.from_rotvec(np.radians((roll or {}).get((digit, k + 1), 0.)) * _unit(segments[k]))
                side_step = np.eye(3)
                if k == 0 and lean:
                    axis = _unit(np.cross(segments[0], palm[:, 1]))
                    side_step = Rotation.from_rotvec(np.radians(lean.get(digit, 0.)) * axis).as_matrix()
                motion[:, joint] = parent = parent @ bend @ side_step @ twist.as_matrix()
                if k < 2:
                    points[:, joints[k + 1]] = points[:, joint] + _apply(motion[:, joint], segments[k])
        result = _arm_targets(source, target, source_rest, points, rest, rest_r, motion, tips, prefix, side)
        lines, wanted, rolls = {}, {}, {}
        for digit in FINGERS:
            joints = [source[f'{prefix}Hand{digit}{k}'] for k in range(1, 4)]
            bones = [target[f'{digit.lower()}_{k:02}_{side}'] for k in range(1, 4)]
            segments = [*np.diff(source_rest[joints], axis=0), tips[joints[2]]]
            line = [points[:, joints[0]]]
            parent = result[target['hand_' + side]]
            for k, (bone, segment) in enumerate(zip(bones, segments), 1):
                line.append(line[-1] + _apply(result[bone], segment))
                local = np.swapaxes(parent, -1, -2) @ result[bone]
                quaternion = Rotation.from_matrix(local).as_quat()
                rolls[digit, k] = np.degrees(2. * np.arctan2(quaternion[:, :3] @ _unit(segment), quaternion[:, 3]))
                wanted[digit, k] = (_apply(result[bone], _unit(segment)), _unit(_apply(motion[:, joints[k - 1]], segment)))
                parent = result[bone]
            lines[digit] = np.stack(line, axis=1)
        return lines, wanted, rolls

    @staticmethod
    def closest(a, b):
        steps = np.linspace(0., 1., 25)[:, None]
        a, b = (np.concatenate([line[:, None, k] + steps * (line[:, None, k + 1] - line[:, None, k])
                                for k in (1, 2)], axis=1) for line in (a, b))
        return np.linalg.norm(a[:, :, None] - b[:, None], axis=-1).min(axis=(1, 2))

    def test_tracked_finger_roll_is_dropped_and_directions_stay(self):
        roll = {('Pinky', 1): 25., ('Pinky', 2): -42., ('Pinky', 3): 12., ('Ring', 2): 10., ('Index', 1): -15.,
                ('Thumb', 1): 20., ('Thumb', 2): -18.}
        for profile in ('manny', 'quinn'):
            for side in ('l', 'r'):
                with self.subTest(profile=profile, side=side):
                    _, wanted, rolls = self.bake(profile, side, [0., 12., 25.], roll)
                    for key, (actual, tracked) in wanted.items():
                        np.testing.assert_allclose(actual, tracked, atol=1e-6, err_msg=str(key))
                        if key != ('Thumb', 1):
                            np.testing.assert_allclose(rolls[key], 0., atol=1e-4, err_msg=str(key))
                    self.assertAlmostEqual(rolls['Thumb', 1][0], 20., places=3)

    def test_crowded_fingers_are_held_apart(self):
        lean = {'Middle': -9., 'Ring': 9.}
        for profile in ('manny', 'quinn'):
            for side in ('l', 'r'):
                with self.subTest(profile=profile, side=side):
                    lines, wanted, _ = self.bake(profile, side, np.linspace(0., 35., 8), lean=lean)
                    self.assertGreater(self.closest(lines['Middle'], lines['Ring']).min(), FINGER_WIDTH - .12)
                    self.assertGreater(self.closest(lines['Index'], lines['Middle']).min(), FINGER_WIDTH - .12)
                    self.assertGreater(self.closest(lines['Ring'], lines['Pinky']).min(), FINGER_WIDTH - .12)
                    for (digit, _), (actual, tracked) in wanted.items():
                        turn = np.degrees(np.arccos(np.clip(np.sum(actual * tracked, axis=-1), -1., 1.)))
                        self.assertLess(turn.max(), 1e-3 if digit == 'Thumb' else 12.)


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


class MannequinKneeTests(unittest.TestCase):
    """The source is the stock rig with its knee joints moved sideways, as on SMPL bodies."""

    def bake(self, profile, bow, flex=0., splay=0., knock=0., body=np.eye(3)):
        """Outward knee offset per side in cm; knee flexion, hip splay and real knock-knee in degrees."""
        target = load_profiles()[profile]
        stock, _ = _world(target)
        tk = target.indices
        mapping = {'Hips':'pelvis', 'Spine':'spine_01', 'Spine1':'spine_03', 'Spine2':'spine_05',
                   'Neck':'neck_01', 'Head':'head'}
        parts = ('UpLeg', 'Leg', 'Foot', 'ToeBase')
        for prefix, side in (('Left', 'l'), ('Right', 'r')):
            mapping.update({prefix+s:b+'_'+side for s, b in zip(
                ('Shoulder', 'Arm', 'ForeArm', 'Hand', *parts), (*ARM, 'thigh', 'calf', 'foot', 'ball'))})
        names = tuple(mapping)
        sk = {name:i for i, name in enumerate(names)}
        rest = stock[[tk[bone] for bone in mapping.values()]].copy()
        pivot = rest[sk['Hips']].copy()
        rotations = np.broadcast_to(body, (len(names), 3, 3)).copy()
        truth = pivot + (rest - pivot) @ body.T
        pose = truth.copy()
        for prefix, amount in zip(('Left', 'Right'), bow):
            hip, knee, ankle, toe = (sk[prefix+part] for part in parts)
            sign = np.sign(rest[hip, 0] - pivot[0])
            axis = _unit(rest[ankle] - rest[hip])
            outward = _unit(np.array([sign, 0., 0.]) - sign*axis[0]*axis)
            thigh = body @ Rotation.from_euler('y', -sign*splay, degrees=True).as_matrix()
            # Swing the foot back about the sideways axis; knock-knee turns it outwards.
            shin = thigh @ Rotation.from_rotvec(np.radians(-flex)*np.array([1., 0., 0.])).as_matrix() \
                @ Rotation.from_euler('y', -sign*knock, degrees=True).as_matrix()
            truth[knee] = truth[hip] + thigh @ (rest[knee] - rest[hip])
            truth[ankle] = truth[knee] + shin @ (rest[ankle] - rest[knee])
            truth[toe] = truth[ankle] + shin @ (rest[toe] - rest[ankle])
            pose[[hip, knee, ankle, toe]] = truth[[hip, knee, ankle, toe]]
            pose[knee] += thigh @ (outward*amount)
            rest[knee] += outward*amount
            rotations[hip], rotations[knee], rotations[ankle], rotations[toe] = thigh, shin, shin, shin
        back = SOURCE_TO_UNREAL.T
        local_p, local_r = retarget(
            names, rest @ back.T / 100., np.broadcast_to(np.eye(3), (len(names), 3, 3)),
            np.repeat(pose[None], 2, axis=0) @ back.T / 100.,
            np.repeat((back @ rotations @ back.T)[None], 2, axis=0), target)
        world_p, world_r = local_p.copy(), local_r.copy()
        for joint, parent in enumerate(target.parents):
            if parent >= 0:
                world_p[:, joint] = world_p[:, parent] + _apply(world_r[:, parent], local_p[:, joint])
                world_r[:, joint] = world_r[:, parent] @ local_r[:, joint]
        # Compare leg shapes from each hip, so the rig's overall scale and placement do not matter.
        result = []
        for prefix, side in (('Left', 'l'), ('Right', 'r')):
            hip, knee, ankle = (sk[prefix+part] for part in parts[:3])
            actual = world_p[0, [tk[bone+'_'+side] for bone in ('thigh', 'calf', 'foot')]]
            result.append((np.diff(actual, axis=0), np.diff(truth[[hip, knee, ankle]], axis=0)))
        return result

    def check(self, **pose):
        for profile in ('manny', 'quinn'):
            for bow in ((0., 0.), (5., 3.), (-2., 4.)):
                with self.subTest(profile=profile, bow=bow, **{k:v for k, v in pose.items() if k != 'body'}):
                    for actual, truth in self.bake(profile, bow, **pose):
                        turned = np.degrees(np.arccos(np.clip(np.sum(_unit(actual)*_unit(truth), axis=-1), -1., 1.)))
                        self.assertLess(turned.max(), .8)

    def test_outset_source_knees_do_not_bow_the_legs(self):
        self.check(flex=15.)

    def test_bent_and_splayed_legs_keep_their_shape(self):
        self.check(flex=70., splay=20.)

    def test_tracked_knock_knees_survive(self):
        self.check(flex=20., knock=6.)

    def test_correction_follows_the_body(self):
        self.check(flex=35., splay=8., body=Rotation.from_euler('zyx', [110., 15., -25.], degrees=True).as_matrix())


class MannequinToeTests(unittest.TestCase):
    def level(self, toes, foot, height):
        """Pitch of the toes afterwards, in degrees, for a foot turned 40 degrees sideways."""
        def ray(pitch):
            return Rotation.from_euler('xz', [pitch, 40.], degrees=True).as_matrix()[:, 1]
        forward = ray(toes)[None]
        after = _apply(_level_toes(forward, ray(foot)[None], np.array([float(height)])), forward)[0]
        if abs(toes) < 85.:
            np.testing.assert_allclose(np.degrees(np.arctan2(-after[0], after[1])), 40., atol=1e-6)
        return np.degrees(np.arcsin(np.clip(after[2], -1., 1.)))

    def test_planted_toes_are_level(self):
        for toes, foot, height in ((-22., -38., 1.6), (14., -5., -1.2), (0., 0., 0.)):
            self.assertAlmostEqual(self.level(toes, foot, height), 0., places=5)

    def test_lifted_toes_stay_as_tracked(self):
        for toes in (-80., -30., 25.):
            self.assertAlmostEqual(self.level(toes, -30., 12.), toes, places=5)

    def test_limit_eases_off_with_height(self):
        pitches = [self.level(-40., -50., height) for height in np.arange(0., 9., .25)]
        self.assertTrue(np.all(np.diff(pitches) <= 1e-6))
        self.assertLess(np.abs(np.diff(pitches)).max(), 4.)
        self.assertAlmostEqual(pitches[-1], -40., places=5)

    def test_toes_do_not_bend_back_past_their_limit(self):
        self.assertAlmostEqual(self.level(-60., -85., 0.), -20., places=5)
        self.assertAlmostEqual(self.level(-10., -85., 0.), -10., places=5)

    def test_bake_keeps_planted_toes_level_and_the_foot_as_tracked(self):
        for profile in ('manny', 'quinn'):
            target = load_profiles()[profile]
            stock, stock_r = _world(target)
            names = {'Hips':'pelvis', 'Spine':'spine_01', 'Spine1':'spine_03', 'Spine2':'spine_05',
                     'Neck':'neck_01', 'Head':'head'}
            for prefix, side in (('Left', 'l'), ('Right', 'r')):
                pairs = zip(('Shoulder', 'Arm', 'ForeArm', 'Hand', 'UpLeg', 'Leg', 'Foot', 'ToeBase'),
                            (*ARM, 'thigh', 'calf', 'foot', 'ball'))
                names.update({prefix+source:bone+'_'+side for source, bone in pairs})
            source = {name:i for i,name in enumerate(names)}
            rest = stock[[target.indices[bone] for bone in names.values()]] @ SOURCE_TO_UNREAL / 100.
            rotations = np.broadcast_to(np.eye(3), (2, len(rest), 3, 3)).copy()
            pose = np.repeat(rest[None], 2, axis=0)
            # Second frame: the left heel is up 35 degrees over a planted ball, the toes lag 20 behind.
            across = _unit(rest[source['LeftUpLeg']] - rest[source['RightUpLeg']])
            foot, ball = source['LeftFoot'], source['LeftToeBase']
            candidates = [Rotation.from_rotvec(across * np.radians(sign * 35.)).as_matrix() for sign in (1., -1.)]
            arm = rest[foot] - rest[ball]
            sign = 1. if (candidates[0] @ arm)[1] > (candidates[1] @ arm)[1] else -1.
            rotations[1, foot] = candidates[0] if sign > 0. else candidates[1]
            rotations[1, ball] = Rotation.from_rotvec(across * np.radians(sign * 20.)).as_matrix()
            pose[1, foot] = rest[ball] + rotations[1, foot] @ arm
            # Lower the hips so the raised heel stays within reach.
            pose[1, source['LeftUpLeg']] += [0., .01, 0.]
            local_p, local_r = retarget(tuple(names), rest, np.broadcast_to(np.eye(3), (len(rest), 3, 3)),
                                        pose, rotations, target)
            world_r = local_r.copy()
            for joint, parent in enumerate(target.parents):
                if parent >= 0:
                    world_r[:, joint] = world_r[:, parent] @ local_r[:, joint]
            for side in 'lr':
                a, b = target.indices['foot_'+side], target.indices['ball_'+side]
                forward = (stock[b] - stock[a]) * [1., 1., 0.]
                pitch = np.degrees(np.arcsin(_unit(_apply(world_r @ stock_r.swapaxes(-1, -2), forward))[:, :, 2]))
                np.testing.assert_allclose(pitch[:, b], 0., atol=1e-4)
                np.testing.assert_allclose(pitch[:, a], [0., -35. if side == 'l' else 0.], atol=.5)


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
