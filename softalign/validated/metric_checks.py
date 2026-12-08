"""Diagnostic reference calculations; no replacements for published metrics.

legacy_lddt mirrors the recovered LDDT_LOSS.py in NumPy. kabsch_tm_fixed
evaluates the TM-shaped score after least-squares superposition of explicitly
matched residues; it is NOT the TMscore executable's optimized superposition.
"""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def distances(x):
    squared = (x * x).sum(-1)
    return np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * x @ x.T, 0) + 1e-8)


def legacy_lddt(query, target, mapping, temperature=1e-4):
    d1, d2 = distances(query), distances(target)
    np.fill_diagonal(d1, 0)
    projected = mapping @ d2 @ mapping.T
    np.fill_diagonal(projected, 0)
    invalid_query = (d1 == 0) | (d1 > 15)
    invalid_target = (projected < 1e-4) | (projected > 15)
    diff = np.sqrt((d1 - projected) ** 2 + 1e-8)
    diff = np.where(invalid_query | invalid_target, 1e4, diff)
    z = (np.asarray([0.5, 1, 2, 4]) - diff[..., None]) / temperature
    sigmoid = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
    denominator = np.sum(~invalid_query)
    return float(sigmoid.sum((0, 1)).mean() / denominator) if denominator else float('nan')


def indexed_legacy_lddt(query, target, qi, ti, temperature=1e-4):
    """Same hard-map score without cubic dense correspondence multiplication.

    Each query residue has at most one partner; target partners may repeat.
    The dense implementation above remains the independent regression reference.
    """
    query, target = np.asarray(query, float), np.asarray(target, float)
    qi, ti = np.asarray(qi, int), np.asarray(ti, int)
    if (qi.shape != ti.shape or len(np.unique(qi)) != len(qi)
            or np.any(qi < 0) or np.any(qi >= len(query))
            or np.any(ti < 0) or np.any(ti >= len(target))):
        raise ValueError('Expected at most one valid partner per query residue')
    d = distances(query)
    i, j = np.where(np.triu((d > 0) & (d <= 15), 1))
    if not len(i):
        return float('nan')
    mapping = np.full(len(query), -1, dtype=int)
    mapping[qi] = ti
    present = (mapping[i] >= 0) & (mapping[j] >= 0)
    denominator = len(i)
    i, j = i[present], j[present]
    x, y = target[mapping[i]], target[mapping[j]]
    sq = np.maximum((x*x).sum(-1) + (y*y).sum(-1) - 2*(x*y).sum(-1), 0)
    projected = np.sqrt(sq + 1e-8)
    valid = (projected >= 1e-4) & (projected <= 15)
    error = np.sqrt((d[i,j] - projected)**2 + 1e-8)
    z = (np.asarray([.5, 1., 2., 4.]) - error[:, None]) / temperature
    sigmoid = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
    return float((sigmoid * valid[:, None]).sum() / (4*denominator))


def kabsch_tm_fixed(query, target, qi, ti, reference_length):
    """Explicitly matched residues only, normalized to full reference length."""
    qi, ti = np.asarray(qi, dtype=int), np.asarray(ti, dtype=int)
    if len(qi) != len(ti) or len(qi) < 3:
        raise ValueError('Need at least three paired indices.')
    if np.any(qi < 0) or np.any(ti < 0) or np.any(qi >= len(query)) or np.any(ti >= len(target)):
        raise ValueError('Invalid residue index; unmatched residues must be excluded.')
    x, y = query[qi].astype(float), target[ti].astype(float)
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(yc.T @ xc)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    sqdist = np.sum((yc @ rotation - xc) ** 2, axis=1)
    d0 = max(0.5, 1.24 * np.cbrt(reference_length - 15) - 1.8)
    return float(np.sum(1 / (1 + sqdist / d0**2)) / reference_length)


def executable_tm(binary, query, projected, reference_length=None):
    """Run recovered TMscore, optionally selecting explicit full-length normalization.

Without reference_length this reproduces the historical call. With it, pass
only real matched coordinates and select the user-normalized output line.
"""
    with tempfile.TemporaryDirectory(prefix='softalign_metric_') as folder:
        paths = [Path(folder) / f'{i}.pdb' for i in range(2)]
        for path, coords in zip(paths, (query, projected)):
            with path.open('w') as handle:
                for i, (x, y, z) in enumerate(coords, 1):
                    handle.write(f'ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n')
                handle.write('END\n')
        command = [str(binary), *(str(p) for p in paths)]
        if reference_length is not None:
            if reference_length < len(query) or len(query) != len(projected):
                raise ValueError('Reference length must cover all explicitly paired residues.')
            command.extend(['-L', str(int(reference_length))])
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        score_output = result.stdout
        if reference_length is not None:
            score_output = '\n'.join(line for line in score_output.splitlines() if 'user-specified LN=' in line)
        matches = re.findall(r'TM-score\s*=\s*([0-9]*\.?[0-9]+)', score_output)
        if not matches:
            raise ValueError('TMscore returned no score: ' + result.stdout[:500])
        return float(matches[0])


def reference_mapping(indices, query_length, target_length):
    """Convert reference indices, treating -1 as an unmatched residue."""
    indices = np.asarray(indices, dtype=int)
    if len(indices) != query_length or np.any(indices < -1) or np.any(indices >= target_length):
        raise ValueError('Invalid reference alignment indices.')
    mapping = np.zeros((query_length, target_length))
    valid = indices >= 0
    mapping[np.flatnonzero(valid), indices[valid]] = 1
    return mapping


def mutual_pairs(mapping):
    """Diagnostic hardening only, not an approved final SW decoding policy.

    Select reciprocal row/column maxima with positive weight. Ties use NumPy's
    first-index rule. This guarantees one-to-one pairs but not sequentiality.
    """
    if mapping.ndim != 2 or not np.isfinite(mapping).all() or np.any(mapping < 0):
        raise ValueError('Need a finite nonnegative correspondence matrix.')
    best_target = mapping.argmax(axis=1)
    best_query = mapping.argmax(axis=0)
    qi = np.arange(len(mapping))
    valid = (best_query[best_target] == qi) & (mapping[qi, best_target] > 0)
    return qi[valid], best_target[valid]


def matched_tm(binary, query, target, qi, ti):
    """TMscore of explicit residue pairs, normalized by the full query length."""
    qi, ti = np.asarray(qi, dtype=int), np.asarray(ti, dtype=int)
    if len(qi) != len(ti) or len(qi) < 3:
        raise ValueError('Need at least three explicit pairs for this diagnostic.')
    if (np.any(qi < 0) or np.any(ti < 0) or np.any(qi >= len(query)) or np.any(ti >= len(target))
            or len(np.unique(qi)) != len(qi) or len(np.unique(ti)) != len(ti)):
        raise ValueError('Correspondence must contain unique valid residue indices.')
    return executable_tm(binary, query[qi], target[ti], reference_length=len(query))


def ca_lddt_explicit(query, target, qi, ti, cutoff=15.):
    """C-alpha-only lDDT on full query neighborhoods; missing pairs score zero.

    No stereochemical checks. Reference-neighbor inclusion is distance < cutoff;
    target distances have no extra inclusion cutoff. Thresholds: 0.5,1,2,4 A.
    Implements the distance-count definition documented by SWISS-MODEL:
    https://swissmodel.expasy.org/lddt/deprecated/help/
    """
    q, t = np.asarray(query, float), np.asarray(target, float)
    qi, ti = np.asarray(qi, int), np.asarray(ti, int)
    if (len(qi) != len(ti) or np.any(qi < 0) or np.any(ti < 0)
            or np.any(qi >= len(q)) or np.any(ti >= len(t))
            or len(np.unique(qi)) != len(qi) or len(np.unique(ti)) != len(ti)):
        raise ValueError('Need unique valid corresponding residue indices.')
    dq = np.linalg.norm(q[:, None] - q[None, :], axis=-1)
    included = (dq < cutoff) & ~np.eye(len(q), dtype=bool)
    denominator = int(included.sum())
    if not denominator:
        return float('nan')
    dt = np.linalg.norm(t[ti, None] - t[None, ti], axis=-1)
    diff = np.abs(dq[np.ix_(qi, qi)] - dt)
    conserved = diff[..., None] < np.array([0.5, 1., 2., 4.])
    numerator = np.sum(conserved * included[np.ix_(qi, qi)][..., None])
    return float(numerator / (4 * denominator))


def synthetic_checks(binary):
    # A non-collinear chain with distances in the LDDT neighborhood range.
    t = np.linspace(0, 5 * np.pi, 64)
    query = np.column_stack((4 * np.cos(t), 4 * np.sin(t), t * 0.9))
    target = query.copy()
    translation = np.asarray([100., -30., 50.])
    cases = {}
    for name, weights in [('identity', np.ones(64)), ('partial', np.r_[np.ones(48), np.zeros(16)]),
                          ('soft_weights', np.linspace(0.4, 1, 64))]:
        mapping = np.diag(weights)
        valid = np.flatnonzero(weights > 0)
        before = executable_tm(binary, query, mapping @ target)
        after = executable_tm(binary, query, mapping @ (target + translation))
        fixed_before = kabsch_tm_fixed(query, target, valid, valid, len(query))
        fixed_after = kabsch_tm_fixed(query, target + translation, valid, valid, len(query))
        ld_before = legacy_lddt(query, target, mapping)
        ld_after = legacy_lddt(query, target + translation, mapping)
        assert abs(fixed_before - fixed_after) < 1e-10
        assert abs(ld_before - ld_after) < 1e-5
        cases[name] = {'legacy_tm': before, 'legacy_tm_after_translation': after,
                       'legacy_tm_delta': after - before,
                       'fixed_pair_kabsch_tm': fixed_before, 'fixed_pair_kabsch_tm_after_translation': fixed_after,
                       'legacy_lddt': ld_before, 'legacy_lddt_after_translation': ld_after}
    assert abs(cases['identity']['legacy_tm'] - 1) < 1e-5
    assert abs(cases['identity']['legacy_lddt'] - 1) < 1e-5
    assert abs(cases['partial']['fixed_pair_kabsch_tm'] - 0.75) < 1e-10
    return cases
