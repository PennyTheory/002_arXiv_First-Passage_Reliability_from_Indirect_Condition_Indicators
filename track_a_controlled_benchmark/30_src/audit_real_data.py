"""Read-only audit of candidate physical-unit data sources."""
from __future__ import annotations
import csv, json
from pathlib import Path

def paderborn_audit(package: str | Path) -> dict:
    root = Path(package)
    with (root/'metadata'/'bearing_ontology.csv').open(newline='', encoding='utf-8') as f:
        bearings = list(csv.DictReader(f))
    with (root/'metadata'/'recording_index.csv').open(newline='', encoding='utf-8') as f:
        recordings = list(csv.DictReader(f))
    ids = {r['bearing_id'] for r in bearings}
    rec_ids = {r['bearing_id'] for r in recordings}
    return {'source':'Paderborn audited reuse package', 'physical_bearings':len(ids),
            'recordings':len(recordings), 'recordings_with_unknown_bearing':len(rec_ids-ids),
            'conditions':sorted({r['condition'] for r in recordings}),
            'independent_unit':'bearing_id', 'qualification':'diagnostic condition monitoring; no run-to-failure trajectory'}

def batch_audit(folder: str | Path) -> dict:
    root = Path(folder)
    files = sorted(root.glob('*.mat'))
    # HDF5 headers are inspected without loading multi-gigabyte arrays.
    import h5py
    out = []
    for f in files:
        with h5py.File(f, 'r') as h:
            batch = h['batch']
            n = int(batch['cycle_life'].shape[0])
            out.append({'file':f.name, 'units':n,
                        'required_groups':sorted(k for k in ('Vdlin','barcode','channel_id','cycle_life','cycles','policy') if k in batch)})
    return {'source':'batchdata_updated_struct_errorcorrect', 'files':out,
            'independent_unit':'cell/channel_id', 'qualification':'cycle-life reliability candidate; role freeze and censoring audit required'}

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--paderborn'); ap.add_argument('--batch'); ap.add_argument('--out', required=True)
    args = ap.parse_args(); result = {}
    if args.paderborn: result['paderborn'] = paderborn_audit(args.paderborn)
    if args.batch: result['batch'] = batch_audit(args.batch)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
