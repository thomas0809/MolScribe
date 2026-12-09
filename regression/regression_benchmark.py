"""MolScribe regression run over a parquet benchmark (columns: image_name, SMILES, image.bytes).

Run once per environment, then compare the two output files with `regression_compare.py`:

    python regression/regression_benchmark.py --parquet MG-GlobalPat.parquet --model swin_base_char_aux_1m680k.pth \
        --out regression/results/py311.parquet

The output keeps, per image: predicted SMILES, molfile, overall confidence, atoms (symbol, x, y, confidence) and
bonds, so a dependency upgrade can be checked for byte-identical predictions, not only for equal accuracy.
"""
import argparse
import json
import platform
import sys
import time
from importlib import metadata

import cv2
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

PKGS = ['torch', 'torchvision', 'timm', 'transformers', 'albumentations', 'albucore', 'OpenNMT-py', 'SmilesPE',
        'numpy', 'opencv-python', 'opencv-python-headless', 'rdkit', 'MolScribe']


def versions():
    out = {'python': platform.python_version()}
    for p in PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def decode(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:  # some TIFFs (e.g. 1-bit CCITT) that cv2.imdecode may refuse: fall back to Pillow
        from io import BytesIO
        from PIL import Image
        return np.array(Image.open(BytesIO(data)).convert('RGB'))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def inchikey(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol) or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    from molscribe import MolScribe

    df = pd.read_parquet(args.parquet)
    if args.limit:
        df = df.head(args.limit)
    model = MolScribe(args.model, device=torch.device(args.device), num_workers=1)

    rows = []
    t0 = time.time()
    names, gts, blobs = df['image_name'].tolist(), df['SMILES'].tolist(), df['image.bytes'].tolist()
    for i in range(0, len(df), args.batch_size):
        imgs = [decode(b) for b in blobs[i:i + args.batch_size]]
        preds = model.predict_images(imgs, return_atoms_bonds=True, return_confidence=True,
                                     batch_size=args.batch_size)
        for j, p in enumerate(preds):
            rows.append({
                'image_name': names[i + j],
                'gt_smiles': gts[i + j],
                'pred_smiles': p['smiles'],
                'molfile': p['molfile'],
                'confidence': float(p['confidence']) if p.get('confidence') is not None else None,
                'atoms': json.dumps([{k: (float(v) if k != 'atom_symbol' else v) for k, v in a.items()}
                                     for a in p['atoms']]),
                'bonds': json.dumps([{'bond_type': b['bond_type'], 'endpoint_atoms': list(b['endpoint_atoms']),
                                      'confidence': float(b['confidence'])} for b in p['bonds']]),
            })
        done = i + len(imgs)
        if done % (args.batch_size * 10) == 0 or done == len(df):
            print(f'{done}/{len(df)}  {time.time() - t0:.0f}s', flush=True)
    elapsed = time.time() - t0

    res = pd.DataFrame(rows)
    res['gt_inchikey'] = res['gt_smiles'].map(inchikey)
    res['pred_inchikey'] = res['pred_smiles'].map(inchikey)
    res['match'] = res['gt_inchikey'].notna() & (res['gt_inchikey'] == res['pred_inchikey'])
    res['match_no_stereo'] = res['gt_inchikey'].notna() & (
        res['gt_inchikey'].str[:14] == res['pred_inchikey'].str[:14])
    res.to_parquet(args.out, index=False)

    summary = {
        'versions': versions(), 'n': len(res), 'device': args.device, 'batch_size': args.batch_size,
        'seconds': round(elapsed, 1), 'sec_per_image': round(elapsed / max(len(res), 1), 3),
        'accuracy_inchikey': round(res['match'].mean(), 4),
        'accuracy_no_stereo': round(res['match_no_stereo'].mean(), 4),
        'invalid_pred': int(res['pred_inchikey'].isna().sum()),
    }
    with open(args.out.rsplit('.', 1)[0] + '.summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    sys.exit(main())
