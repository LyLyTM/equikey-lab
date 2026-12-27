"""Print the 10 exact benchmark tables for equikey-lab."""
from fractions import Fraction as F

from equikey.core import (
    accumulation, augmentation_coverage, census, census_by_class,
    census_by_translation, coverage_vs_tolerance, quantised_census,
    reflection_gap, rotation_gap, rotation_snap_sweep, scale_sweep,
    symmetry_ambiguity, translation_noise_sweep, wall_census,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def main():
    print("== 1. Census: 24 cube rotations x 125 translations = 3000 poses ==")
    for name, (ok, err, tot) in census().items():
        print(f"  {name:18s} success {pct(ok):>8s}  mean err2 {float(err):.4f}")

    print("== 2. Translation-only predictor by rotation angle class ==")
    for cls, (ok, err, n) in sorted(census_by_class().items()):
        print(f"  {cls:7s} ({n:2d} rotations) success {pct(ok):>8s}"
              f"  mean err2 {float(err):.4f}")

    print("== 3. Rotation-only predictor by |t|^2 shell ==")
    shells = census_by_translation()
    print("  " + "  ".join(f"|t|^2={s}:{pct(r)}"
                            for s, r in list(shells.items())[:8]))

    print("== 4. Symmetry ambiguity (pose known only up to symmetry group) ==")
    for name, half in (("brick 3x2x1", (F(3), F(2), F(1))),
                       ("square prism 2x2x1", (F(2), F(2), F(1))),
                       ("cube 1x1x1", (F(1), F(1), F(1)))):
        r = symmetry_ambiguity(half)
        print(f"  {name:18s} |H|={r['group_size']:2d} success "
              f"{pct(r['success']):>8s}  axis keypose {pct(r['axis_success'])}"
              f"  mean err2 {float(r['mean_err2']):.4f}")

    print("== 5. Quantised pose estimate (t snapped to integers) ==")
    ok, err, tot = quantised_census()
    print(f"  success {pct(ok)} over {tot} poses, mean err2 {err} "
          f"(tolerance boundary is 1/4)")

    print("== 6. Rotation snap sweep (rational rotations about z) ==")
    for cos, sin, is_id, ok, err in rotation_snap_sweep():
        print(f"  cos={str(cos):>6s} sin={str(sin):>6s} snapped_to="
              f"{'identity' if is_id else '90deg   '} success {ok}"
              f"  mean err2 {float(err):.4f}")

    print("== 7. Translation estimate noise / object scale (outside SE3) ==")
    for delta, ok, err in translation_noise_sweep():
        print(f"  delta={str(delta):>4s} success {ok}  mean err2 {float(err):.4f}")
    for s, ok, err in scale_sweep():
        print(f"  scale={str(s):>4s} success {ok}  mean err2 {float(err):.4f}")
    r = reflection_gap()
    print(f"  reflection: best SE(3) mean err2 {r['best_mean_err2']}, "
          f"any success {r['any_success']}, signed volume "
          f"{r['vol']} -> {r['vol_mirrored']}")

    print("== 8. Augmentation coverage vs equivariance ==")
    print(f"  nearest distinct rotation sits at mean err2 {rotation_gap()}"
          " (tolerance 1/4)")
    for k in (1, 2, 3, 4):
        print(f"  best {k} memorised rotations cover "
              f"{pct(augmentation_coverage(k))} of 24")
    for tol, cov in coverage_vs_tolerance():
        print(f"  tolerance err2<={str(tol):>4s}: one memorised rotation "
              f"covers {pct(cov)}")

    print("== 9. Sparse keypose through wall gap: greedy dense follower ==")
    for gap_y, direct, via_gap, optimal in wall_census():
        print(f"  gap_y={gap_y:+d} direct {direct}  via keypose {via_gap}"
              f"  BFS optimal {optimal}")

    print("== 10. Error accumulation: open loop vs re-grounded ==")
    for k in (1, 2, 4, 8):
        (ok_o, e_o, m_o), (ok_g, e_g, m_g) = accumulation(k)
        print(f"  K={k} open-loop success {pct(ok_o):>8s} E[err2] "
              f"{float(e_o):.4f} max {m_o} | re-grounded {pct(ok_g)} "
              f"E[err2] {float(e_g):.4f} max {m_g}")


if __name__ == "__main__":
    main()
