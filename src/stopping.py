"""Replay stopping rules and grade acceptance against stored exact values.

Run python src/stopping.py for the manuscript tables and coverage figure.
No simulation, external service or reference rebuild is needed.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from convergence_tests import ACTIVE, EPS, RATIOS, SCREEN, capped, exact, runs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEPTHS = range(5, 11)
ANGLES = range(1, 16)


def grid(data, t, angles=ANGLES):
    values = np.asarray([data[t, k] for k in angles], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid grid at T={t}")
    return values


def distance(x, y):
    return float(np.max(np.abs(x - y)))


def first_stop(values, width, tol=EPS):
    """First window with all pairwise gaps <= tol. No exact data enter this decision."""
    if width < 2:
        raise ValueError("A window needs at least two estimates")
    for end in range(width, len(values) + 1):
        gap = np.ptp(values[end - width : end], axis=0).max()
        if gap <= tol:
            return end - 1, float(gap)
    return None


def replay(steps, ref, *, family="cap", by_angle=False, widths=(2, 3)):
    """Grade the first eligible window of an ordered sequence of (setting, estimates)."""
    for t in DEPTHS:
        # The full-lattice chi=128 sweep begins at T=8.
        levels = [
            (b, grid(data, t)) for b, data in steps if not (family == "network, full" and b == 128 and t < 8)
        ]
        target = grid(ref, t)
        for k in ANGLES if by_angle else [None]:
            ix = slice(None) if k is None else k - 1
            values = [v[ix] for _, v in levels]
            for width in widths:
                row = dict(width=width, T=t, outcome="no stop", tried=len(levels))
                if k is not None:
                    row["k"] = k
                stop = first_stop(values, width)
                if stop is not None:
                    i, gap = stop
                    err = distance(values[i], target[ix])
                    b = levels[i][0]
                    row.update(
                        outcome="wrong" if err > EPS else "correct",
                        tried=i + 1,
                        setting=1 / b if family == "threshold" else b,
                        gap=gap,
                        error=err,
                    )
                yield row


def stopping_tables(families, ref):
    caps = sorted(families["cap"])
    schedules = {
        "dense": ("cap", caps),
        "start_10k": ("cap", [b for b in caps if b >= 10000]),
        "start_100k": ("cap", [b for b in caps if b >= 100000]),
        "coarse_100k": ("cap", [100000, 200000, 500000, 1000000]),
        "coarse": ("cap", [10000, 50000, 200000, 1000000]),
        "decades": ("cap", [10000, 100000, 1000000]),
        "threshold": ("threshold", sorted(families["threshold"])),
        "full_BP": ("network, full", [16, 32, 64, 128]),
    }
    rows = []
    for name, (family, settings) in schedules.items():
        steps = [(b, families[family][b]) for b in settings]
        for row in replay(steps, ref, family=family):
            rows.append(dict(schedule=name, **row))
    return rows


def starting_caps(caps, ref):
    """Keep every subsequent cap, varying only the starting point."""
    steps = sorted(caps.items())
    return [
        dict(start=b, **row)
        for i, (b, _) in enumerate(steps)
        for row in replay(steps[i:], ref, widths=range(2, min(3, len(steps) - i) + 1))
    ]


def stratify(caps, ref):
    rows = []
    for t in DEPTHS:
        values = {b: grid(v, t) for b, v in caps.items()}
        bad = {b: distance(v, grid(ref, t)) > EPS for b, v in values.items()}
        for lo, hi in RATIOS:
            pairs = [(a, b) for a, b in combinations(sorted(caps), 2) if lo <= b / a < hi]
            accepted = [b for a, b in pairs if distance(values[a], values[b]) <= EPS]
            rows.append(
                dict(
                    T=t,
                    ratio_min=lo,
                    pairs=len(pairs),
                    outside=sum(bad[b] for a, b in pairs),
                    accepted=len(accepted),
                    false=sum(bad[b] for b in accepted),
                    distinct_accepted=len(set(accepted)),
                )
            )
    return rows


def classify(scores, errors, limit=EPS, tol=EPS):
    accept, bad = np.asarray(scores) <= limit, np.asarray(errors) > tol
    return dict(
        correct_accept=int(sum(accept & ~bad)),
        false_accept=int(sum(accept & bad)),
        correct_reject=int(sum(~accept & bad)),
        false_reject=int(sum(~accept & ~bad)),
    )


def cross_method(name, families, ref, depths, chis, *, network="network, light cone"):
    rows = []
    for chi in chis:
        bp = families[network][chi]
        for t in depths:
            target, check = grid(ref, t), grid(bp, t)
            for b, data in sorted(families["cap"].items()):
                value = grid(data, t)
                rows.append(
                    dict(
                        observable=name,
                        T=t,
                        chi=chi,
                        cap=b,
                        error=distance(value, target),
                        gap=distance(value, check),
                        bp_error=distance(check, target),
                    )
                )
    return rows


def coverage_data():
    """Matched populations. Each larger cap enters once per depth, not once per pair."""
    caps, depths, get = capped(62)
    bp = runs(62)["network, light cone"][64]
    points = []
    for t in depths:
        for a, b in zip(caps, caps[1:]):
            values, loss, error = get(b, t)
            points.append([abs(values - get(a, t)[0]), loss, abs(values - grid(bp, t)), error])
    data = np.asarray(points)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite coverage data")
    angles = np.hstack(points)
    return data.max(axis=2).T, angles[:, angles[1] > ACTIVE]


def risk_curve(scores, errors, tol=EPS):
    """Return attainable accepted fractions and fractions wrong among accepted.

    A tie enters all at once. At zero acceptances the second fraction is undefined.
    """
    order = np.argsort(scores)
    counts = np.r_[np.flatnonzero(np.diff(scores[order])) + 1, len(scores)]
    failures = np.cumsum(errors[order] > tol)[counts - 1]
    return counts / len(scores), failures / counts


def plot_coverage():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    import figstyle

    panels = coverage_data()
    labels = ["Adjacent caps", "Lost norm", r"Gap to BP ($\chi=64$)"]
    colors = [figstyle.CAP, figstyle.LOST_NORM, figstyle.NETWORK]
    figstyle.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.WIDTH_IN, 2.75))
    summary = []
    for ax, data, title in zip(axes, panels, ["(a) Whole grids", "(b) Single angles"]):
        tag, name = title.split(" ", 1)
        errors = data[-1]
        base = np.mean(errors > EPS)
        ax.axhline(base, ls=":", color=figstyle.MUTED, lw=1.1, label="All results")
        for scores, label, color, style, limit in zip(data[:3], labels, colors, ["-", "--", "-."], [EPS, SCREEN, EPS]):
            marker = figstyle.MARKER[color]
            x, y = risk_curve(scores, errors)
            ax.plot(x, y, style, color=color, lw=1.3, label=label)
            accepted = scores <= limit
            if accepted.any():
                ax.plot(
                    accepted.mean(),
                    np.mean(errors[accepted] > EPS),
                    marker=marker,
                    ms=5,
                    color=color,
                    mec="white",
                    mew=0.55,
                    zorder=5,
                )
            summary.append(dict(panel=title, n=len(errors), score=label, **classify(scores, errors, limit)))
        ax.set_title(rf"$\mathbf{{{tag}}}$ {name}  ($n={len(errors)}$)", loc="left")
        ax.set_xlabel("Fraction accepted")
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(-0.04 * base, 1.14 * max(base, ax.get_ylim()[1]))
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color=figstyle.GRID, lw=0.5)
    axes[0].set_ylabel("Fraction wrong among accepted")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.88, bottom=0.29, wspace=0.28)
    figstyle.save(fig, RESULTS / "figures" / "coverage")
    plt.close(fig)
    return summary


def extension(mode):
    from extension_runs import jobs

    rows = json.loads((RESULTS / f"extension_{mode}.json").read_text())
    if [tuple(r["job"]) for r in rows] != list(jobs(mode)):
        raise ValueError(f"Missing or duplicate {mode} measurements")
    return rows


def pair_study():
    from extension_runs import DEPTHS as depths

    ref = {(row["job"][2], k): v for row in extension("exact") for k, v in enumerate(row["expval"])}
    caps, network, lost = {}, {}, {}
    for row in extension("pair"):
        method, b, t, k = row["job"]
        if method == "cap":
            for depth in depths:
                caps.setdefault(b, {})[depth, k] = row["expval"][depth]
                lost[b, depth, k] = 1 - row["norm_sq"][depth]
        else:
            network.setdefault(b, {})[t, k] = row["expval"]
    families = {"cap": caps, "network, light cone": network}
    errors = {
        f"{name} {b}": [distance(grid(v, t, range(17)), grid(ref, t, range(17))) for t in depths]
        for name, settings in families.items()
        for b, v in settings.items()
    }
    points = [
        (loss, abs(caps[b][t, k] - ref[t, k]))
        for (b, t, k), loss in lost.items()
        if k in ANGLES and loss > ACTIVE
    ]
    return (
        errors,
        classify(*zip(*points), limit=SCREEN),
        cross_method("ZZ", families, ref, depths, sorted(network)),
    )


def order_study(ref):
    from extension_runs import ORDERS

    vals = {tuple(r["job"]): r["expval"] for r in extension("order")}
    rows = []
    for method, chi, t, k in vals:
        if method != "forward":
            continue
        v = {order: vals[order, chi, t, k] for order in ORDERS}
        rows.append(
            dict(
                T=t,
                k=k,
                chi=chi,
                spread=float(np.ptp([v[m] for m in ORDERS[:3]])),
                bp_shift=abs(v["forward"] - v["reverse_messages"]),
                errors={m: abs(x - ref[t, k]) for m, x in v.items()},
            )
        )
    return rows


if __name__ == "__main__":
    ref, fam = exact(62), runs(62)
    stops = stopping_tables(fam, ref)
    angles = list(replay(sorted(fam["threshold"].items()), ref, family="threshold", by_angle=True))
    for width in (2, 3):
        print("threshold by angle", width, Counter(r["outcome"] for r in angles if r["width"] == width))
    full = cross_method("Z62", fam, ref, DEPTHS, (16, 32, 64), network="network, full")
    for chi in (16, 32, 64):
        selected = [r for r in full if r["chi"] == chi]
        both = sum(r["error"] > EPS and r["bp_error"] > EPS for r in selected)
        print(
            "full lattice",
            chi,
            "both outside",
            both,
            classify([r["gap"] for r in selected], [r["error"] for r in selected]),
        )
    depth_stats = stratify(fam["cap"], ref)
    for name, width in dict.fromkeys((r["schedule"], r["width"]) for r in stops):
        print(
            name, width, Counter(r["outcome"] for r in stops if (r["schedule"], r["width"]) == (name, width))
        )
    for t in DEPTHS:
        by_ratio = [r for r in depth_stats if r["T"] == t]
        print(
            f"T={t}",
            {k: sum(r[k] for r in by_ratio) for k in ("pairs", "outside", "accepted", "false")},
            "ratio >= 50",
            by_ratio[-1],
        )
    cross = [
        row
        for q in (62, 53, 26)
        for row in cross_method(f"Z{q}", runs(q), exact(q), range(5, 11 if q == 62 else 10), (32, 64, 128))
    ]
    pair, screen, pair_cross = pair_study()
    print(pair, screen)
    for label, data in (("Single sites", cross), ("Pair", pair_cross)):
        print(label)
        for chi in sorted({r["chi"] for r in data}):
            selected = [r for r in data if r["chi"] == chi]
            for eps in (EPS, 0.015, 0.01):
                print(
                    chi, eps, classify([r["gap"] for r in selected], [r["error"] for r in selected], eps, eps)
                )
    order = order_study(ref)
    print("largest spread", max(order, key=lambda r: r["spread"]))
    print("spread above 0.001", sum(r["spread"] > 0.001 for r in order))
    print("largest BP shift", max(r["bp_shift"] for r in order))
    summary = dict(
        tolerance=EPS,
        stops=stops,
        starting_caps=starting_caps(fam["cap"], ref),
        threshold_by_angle=angles,
        full_lattice_cross=full,
        ratios=depth_stats,
        cross=cross + pair_cross,
        order=order,
        pair_errors=pair,
        pair_screen=screen,
        coverage=plot_coverage(),
    )
    (RESULTS / "stopping.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
