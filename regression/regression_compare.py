"""Compare two outputs of regression_benchmark.py (reference vs candidate), per image.

    python regression/regression_compare.py regression/results/py311.parquet regression/results/py313.parquet

Reports accuracy of both, how many predictions are byte-identical (SMILES, molfile, atoms/bonds), how many only differ
in confidence / coordinates (float noise), and lists the images whose SMILES changed with the effect on correctness.
Exit code 1 when any predicted SMILES differs (use --tolerate N to allow N changed images).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd


def atoms_delta(a, b):
    a, b = json.loads(a), json.loads(b)
    if len(a) != len(b) or any(x['atom_symbol'] != y['atom_symbol'] for x, y in zip(a, b)):
        return None
    if not a:
        return 0.0, 0.0
    xy = max(max(abs(x['x'] - y['x']), abs(x['y'] - y['y'])) for x, y in zip(a, b))
    conf = max(abs(x.get('confidence', 0) - y.get('confidence', 0)) for x, y in zip(a, b))
    return xy, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reference')
    ap.add_argument('candidate')
    ap.add_argument('--tolerate', type=int, default=0)
    ap.add_argument('--show', type=int, default=30)
    args = ap.parse_args()

    ref = pd.read_parquet(args.reference)
    cand = pd.read_parquet(args.candidate)
    m = ref.merge(cand, on='image_name', suffixes=('_ref', '_new'), validate='one_to_one')
    assert len(m) == len(ref) == len(cand), (len(m), len(ref), len(cand))

    same_smiles = m['pred_smiles_ref'] == m['pred_smiles_new']
    same_molfile = m['molfile_ref'] == m['molfile_new']
    same_bonds_topology = [
        [(b['bond_type'], tuple(b['endpoint_atoms'])) for b in json.loads(x)] ==
        [(b['bond_type'], tuple(b['endpoint_atoms'])) for b in json.loads(y)]
        for x, y in zip(m['bonds_ref'], m['bonds_new'])]
    deltas = [atoms_delta(a, b) for a, b in zip(m['atoms_ref'], m['atoms_new'])]
    same_atoms_symbols = np.array([d is not None for d in deltas])
    max_xy = max((d[0] for d in deltas if d is not None), default=0.0)
    max_atom_conf = max((d[1] for d in deltas if d is not None), default=0.0)
    conf_diff = (m['confidence_ref'] - m['confidence_new']).abs()
    identical = same_smiles & same_molfile & (m['atoms_ref'] == m['atoms_new']) & (m['bonds_ref'] == m['bonds_new'])

    print(f"images: {len(m)}")
    print(f"accuracy (InChIKey)     ref {m['match_ref'].mean():.4f}  new {m['match_new'].mean():.4f}  "
          f"({int(m['match_new'].sum()) - int(m['match_ref'].sum()):+d} images)")
    print(f"accuracy (no stereo)    ref {m['match_no_stereo_ref'].mean():.4f}  new {m['match_no_stereo_new'].mean():.4f}  "
          f"({int(m['match_no_stereo_new'].sum()) - int(m['match_no_stereo_ref'].sum()):+d} images)")
    print(f"fully identical output (smiles+molfile+atoms+bonds incl. floats): {int(identical.sum())}/{len(m)}")
    print(f"same SMILES: {int(same_smiles.sum())}/{len(m)}   same molfile: {int(same_molfile.sum())}/{len(m)}")
    print(f"same atom symbols: {int(same_atoms_symbols.sum())}/{len(m)}   same bond graph: {int(sum(same_bonds_topology))}/{len(m)}")
    print(f"max |d confidence| {conf_diff.max():.3g}   max |d atom xy| {max_xy:.3g}   max |d atom conf| {max_atom_conf:.3g}")

    changed = m[~same_smiles]
    if len(changed):
        print(f"\n{len(changed)} images with a different SMILES:")
        for _, r in changed.head(args.show).iterrows():
            eff = {(True, True): 'both correct', (False, False): 'both wrong', (True, False): 'REGRESSION',
                   (False, True): 'improvement'}[(bool(r['match_ref']), bool(r['match_new']))]
            print(f"  {r['image_name']:<32} [{eff}]  conf {r['confidence_ref']:.3f} -> {r['confidence_new']:.3f}\n"
                  f"      ref: {r['pred_smiles_ref']}\n      new: {r['pred_smiles_new']}")
    return 0 if len(changed) <= args.tolerate else 1


if __name__ == '__main__':
    sys.exit(main())
