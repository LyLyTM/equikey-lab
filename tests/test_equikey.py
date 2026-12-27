import unittest
from fractions import Fraction as F

from equikey.core import (
    IDENTITY, KEYPOSES, ZERO, accumulation, apply, augmentation_coverage,
    census, census_by_class, census_by_translation, coverage_vs_tolerance,
    cube_rotations, det, predict, quantised_census, reflection_gap,
    rotation_class, rotation_gap, rotation_snap_sweep, scale_sweep,
    snap_translation, success, symmetry_ambiguity, symmetry_group,
    translation_noise_sweep, true_keyposes, wall_census,
)


class TestRotations(unittest.TestCase):
    def test_24_rotations(self):
        self.assertEqual(len(cube_rotations()), 24)

    def test_all_det_one(self):
        self.assertTrue(all(det(R) == 1 for R in cube_rotations()))

    def test_angle_classes(self):
        from collections import Counter
        counts = Counter(rotation_class(R) for R in cube_rotations())
        self.assertEqual(counts, {"0deg": 1, "90deg": 6,
                                  "120deg": 8, "180deg": 9})


class TestCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = census()

    def test_equivariant_perfect(self):
        ok, err, tot = self.c["equivariant"]
        self.assertEqual((ok, err, tot), (F(1), F(0), 3000))

    def test_absolute_one_cell(self):
        self.assertEqual(self.c["absolute"][0], F(1, 3000))

    def test_translation_only_identity_rotations(self):
        self.assertEqual(self.c["translation_only"][0], F(1, 24))

    def test_rotation_only_zero_translation(self):
        self.assertEqual(self.c["rotation_only"][0], F(1, 125))

    def test_mean_errors(self):
        self.assertEqual(self.c["absolute"][1], F(33, 2))
        self.assertEqual(self.c["translation_only"][1], F(21, 2))
        self.assertEqual(self.c["rotation_only"][1], F(6))

    def test_by_class(self):
        by = census_by_class()
        self.assertEqual(by["0deg"][0], F(1))
        for cls in ("90deg", "120deg", "180deg"):
            self.assertEqual(by[cls][0], F(0))
        self.assertEqual(by["180deg"][1], F(14))
        self.assertEqual(by["90deg"][1], F(7))

    def test_by_translation_shell(self):
        shells = census_by_translation()
        self.assertEqual(shells[0], F(1))
        self.assertTrue(all(r == 0 for s, r in shells.items() if s > 0))


class TestSymmetry(unittest.TestCase):
    def test_group_sizes(self):
        self.assertEqual(len(symmetry_group((F(3), F(2), F(1)))), 4)
        self.assertEqual(len(symmetry_group((F(2), F(2), F(1)))), 8)
        self.assertEqual(len(symmetry_group((F(1), F(1), F(1)))), 24)

    def test_success_is_one_over_group(self):
        for half in ((F(3), F(2), F(1)), (F(2), F(2), F(1)),
                     (F(1), F(1), F(1))):
            r = symmetry_ambiguity(half)
            self.assertEqual(r["success"], F(1, r["group_size"]))

    def test_axis_keypose_safer(self):
        r = symmetry_ambiguity((F(2), F(2), F(1)))
        self.assertEqual(r["axis_success"], F(1, 2))
        self.assertGreater(r["axis_success"], r["success"])


class TestPoseNoise(unittest.TestCase):
    def test_snap_translation(self):
        self.assertEqual(snap_translation((F(1, 2), F(-1, 2), F(3, 4))),
                         (F(1), F(0), F(1)))

    def test_quantised_census(self):
        ok, err, tot = quantised_census()
        self.assertEqual(ok, F(397, 729))
        self.assertEqual(err, F(1, 4))   # exactly the tolerance boundary
        self.assertEqual(tot, 17496)

    def test_rotation_snap_sweep(self):
        rows = rotation_snap_sweep()
        self.assertTrue(rows[0][3] and rows[-1][3])       # 0 and 90 deg
        self.assertFalse(rows[3][3])                       # ~37 deg fails
        self.assertEqual(rows[3][4], rows[4][4])           # symmetric snap

    def test_translation_noise_boundary(self):
        rows = translation_noise_sweep()
        self.assertEqual([r[1] for r in rows],
                         [True, True, True, False, False])


class TestOutsideSE3(unittest.TestCase):
    def test_scale_window(self):
        rows = scale_sweep()
        self.assertEqual([r[1] for r in rows],
                         [False, False, True, True, True, False, False,
                          False])

    def test_scale_error_symmetric(self):
        rows = dict((s, e) for s, _, e in scale_sweep())
        self.assertEqual(rows[F(3, 4)], rows[F(5, 4)])

    def test_reflection_unreachable(self):
        r = reflection_gap()
        self.assertFalse(r["any_success"])
        self.assertEqual(r["best_mean_err2"], F(2))
        self.assertEqual(r["vol"], -r["vol_mirrored"])


class TestAugmentation(unittest.TestCase):
    def test_coverage_is_k_over_24(self):
        for k in (1, 2, 3, 4):
            self.assertEqual(augmentation_coverage(k), F(k, 24))

    def test_rotation_gap_far_above_tolerance(self):
        self.assertEqual(rotation_gap(), F(11, 2))

    def test_tolerance_must_grow_28x(self):
        rows = coverage_vs_tolerance()
        self.assertEqual(rows[0][1], F(1, 24))
        self.assertEqual(rows[-1][1], F(7, 24))


class TestSparseKeyposes(unittest.TestCase):
    def test_direct_greedy_stuck_except_centre_gap(self):
        for gap_y, direct, via_gap, optimal in wall_census():
            self.assertEqual(direct[0], gap_y == 0)
            self.assertTrue(via_gap[0])

    def test_via_gap_is_bfs_optimal(self):
        for gap_y, direct, via_gap, optimal in wall_census():
            self.assertEqual(via_gap[1], optimal)


class TestAccumulation(unittest.TestCase):
    def test_open_loop_decays(self):
        self.assertEqual(accumulation(4)[0][0], F(7, 8))
        self.assertEqual(accumulation(8)[0][0], F(91, 128))

    def test_regrounded_constant(self):
        for k in (1, 2, 4, 8):
            ok, err, mx = accumulation(k)[1]
            self.assertEqual((ok, err, mx), (F(1), F(1, 16), F(1, 4)))

    def test_open_loop_variance_grows_linearly(self):
        for k in (1, 2, 4, 8):
            self.assertEqual(accumulation(k)[0][1], F(k, 16))


if __name__ == "__main__":
    unittest.main()
