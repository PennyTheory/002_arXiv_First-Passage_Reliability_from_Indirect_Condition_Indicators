import csv, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_paderborn_audit_uses_bearing_as_unit(tmp_path):
    package = tmp_path/'package'
    (package/'metadata').mkdir(parents=True)
    with (package/'metadata'/'bearing_ontology.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['bearing_id']); w.writerows([['K001'],['K002']])
    with (package/'metadata'/'recording_index.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['bearing_id','condition']); w.writerows([['K001','N09'],['K001','N15']])
    out = tmp_path/'audit.json'
    subprocess.run([sys.executable, str(ROOT/'30_src'/'audit_real_data.py'),
                    '--paderborn',str(package),
                    '--out',str(out)], check=True)
    d=json.loads(out.read_text())['paderborn']
    assert d['physical_bearings'] == 2 and d['independent_unit'] == 'bearing_id'
