"""Vertical crossings of a known two-lithology midpoint, in physical inches."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np


def midpoint(record):
    p = record.get("parameters", {})
    palette = p.get("palette_log10rho", [])
    visible = {layer["palette_index"] for layer in p.get("visible_layers", [])}
    if len(palette) == 2 and visible == {0, 1} and not p.get("fluid_contact"):
        return float(np.mean(palette))
    return None


def crossings(column, threshold):
    """Positions in cell-centre index units; equality belongs to the high side."""
    high = column >= threshold
    idx = np.flatnonzero(high[1:] != high[:-1])
    pos = idx + (threshold - column[idx]) / (column[idx + 1] - column[idx])
    return pos, high[idx + 1]


def match_edges(truth, pred, radius):
    """Ordered matching: most same-direction pairs, then least total offset."""
    pos, up = truth
    estimate, sign = pred
    choices = [
        np.flatnonzero((sign == d) & (np.abs(estimate - v) <= radius)).tolist() for v, d in zip(pos, up)
    ]

    @lru_cache(None)
    def solve(i, first):
        if i == len(pos):
            return 0, 0.0, ()
        options = [solve(i + 1, first)]
        for j in choices[i]:
            if j >= first:
                n, cost, pairs = solve(i + 1, j + 1)
                options.append((n - 1, cost + abs(pos[i] - estimate[j]), ((i, j),) + pairs))
        return min(options)

    return dict(solve(0, 0)[2])


def describe(values):
    if not len(values):
        return {"n": 0, "median": None, "p90": None, "p95": None}
    median, p90, p95 = np.percentile(values, [50, 90, 95]).tolist()
    return {"n": len(values), "median": median, "p90": p90, "p95": p95}


def bed_contrast(column, edges, i):
    # Represent each bed by its median, using cell centres inside the crossings.
    indices = np.arange(len(column))
    levels = []
    limits = [
        edges[i - 1] if i else -1,
        edges[i],
        edges[i + 1],
        edges[i + 2] if i + 2 < len(edges) else len(column),
    ]
    for left, right in zip(limits, limits[1:]):
        piece = column[(indices >= left) & (indices < right)]
        if not len(piece):
            return None
        levels.append(float(np.median(piece)))
    return (abs(levels[1] - levels[0]) + abs(levels[1] - levels[2])) / 2


class Geometry:
    def __init__(self, grid):
        self.dz = 12 * np.ptp(grid["z_bounds_ft"]) / grid["nz"]
        self.counts = Counter()
        self.matched = Counter()
        self.offsets = []
        self.beds = {k: defaultdict(list) for k in ("1–3", "4–6", "7+")}
        self.totals = Counter()
        self.profile = None
        self.rank = None

    def observe(self, truth, pred, record):
        self.counts["evaluated_samples"] += 1
        threshold = midpoint(record)
        if threshold is None:
            return
        self.counts["eligible_samples"] += 1
        for col in range(truth.shape[1]):
            actual = crossings(truth[:, col], threshold)
            estimated = crossings(pred[:, col], threshold)
            z, zp = actual[0], estimated[0]
            self.counts.update(true_edges=len(z), predicted_edges=len(zp))
            for radius in (3, 6, 9):
                pairs = match_edges(actual, estimated, radius / self.dz)
                self.matched[radius] += len(pairs)
                if radius == 6:
                    primary = pairs
            self.offsets.extend((zp[j] - z[i]) * self.dz for i, j in primary.items())
            for i, width in enumerate(np.diff(z)):
                cells = int(np.ceil(z[i + 1]) - np.ceil(z[i]))
                group = "1–3" if cells <= 3 else "4–6" if cells <= 6 else "7+"
                self.totals[group] += 1
                j = primary.get(i)
                detected = j is not None and primary.get(i + 1) == j + 1
                rank = (cells, abs(col - (truth.shape[1] - 1) / 2), record["sample_id"], col)
                if self.rank is None or rank < self.rank:
                    self.rank = rank
                    self.profile = (
                        truth.copy(),
                        pred.copy(),
                        col,
                        record["sample_id"],
                        threshold,
                        z[i : i + 2].copy(),
                        zp[j : j + 2].copy() if detected else np.array([]),
                    )
                if detected:
                    bed = self.beds[group]
                    bed["width"].append(float(((zp[j + 1] - zp[j]) - width) * self.dz))
                    a = bed_contrast(truth[:, col], z, i)
                    b = bed_contrast(pred[:, col], zp, j)
                    if a is not None and a > 0 and b is not None:
                        bed["contrast"].append(b / a)

    def summary(self):
        true, pred = self.counts["true_edges"], self.counts["predicted_edges"]
        matched = self.matched[6]
        layers = {}
        for group, bed in self.beds.items():
            total, found = self.totals[group], len(bed["width"])
            layers[group] = dict(
                total=total,
                found=found,
                missed=total - found,
                missed_fraction=(total - found) / total if total else None,
                signed_thickness_error_in=describe(bed["width"]),
                abs_thickness_error_in=describe(np.abs(bed["width"])),
                contrast_ratio=describe(bed["contrast"]),
                missing_contrast=found - len(bed["contrast"]),
            )
        return dict(
            evaluated=self.counts["evaluated_samples"],
            eligible=self.counts["eligible_samples"],
            true_edges=true,
            predicted_edges=pred,
            matched=matched,
            missed_edges=true - matched,
            extra_edges=pred - matched,
            missed_fraction=(true - matched) / true if true else None,
            extra_fraction=(pred - matched) / pred if pred else None,
            signed_offset_in=describe(self.offsets),
            abs_offset_in=describe(np.abs(self.offsets)),
            recall_by_radius_in={str(r): self.matched[r] / true if true else None for r in (3, 6, 9)},
            layers=layers,
        )
