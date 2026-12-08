"""Extract SHED 2025 research columns without recoding or dropping rows.
Usage: python prepare_shed.py public2025.csv --output-dir .
Requires Python 3 standard library only.
"""
import argparse
import csv
from pathlib import Path
from collections import Counter

TECHNICAL = ['shedid', 'year', 'weight', 'weight_pop', 'panel_weight', 'panel_weight_pop', 'ppstaten', 'ppreg4', 'ppreg9', 'ppmsacat']
PREDICTORS_A = ['ppage', 'ppgender', 'ppeduc5', 'ppinc7', 'ppemploy', 'D1I', 'ppmarit5', 'pphhsize', 'ppkid017', 'pprent', 'I9', 'I21_a', 'ppethm']
PREDICTORS_B = ['FL0'] + PREDICTORS_A
OUTCOMES = ['EF1', 'I20', 'K21_c', 'BNPL1']
CORE = TECHNICAL + PREDICTORS_B + OUTCOMES
SUPPLEMENTARY = ['shedid', 'K21_d', 'K21_a', 'DC4', 'A6', 'B7_a', 'ppfsasset', 'A0', 'INF3_c', 'INF3_d', 'INF3_e', 'EF3_a', 'EF3_c', 'ppfs1482', 'pay_casheqv']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--output-dir', type=Path, default=Path('.'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dests = [args.output_dir / 'SHED_2025_selected.csv', args.output_dir / 'SHED_2025_supplementary.csv']
    if args.source.resolve() in [d.resolve() for d in dests]:
        raise ValueError('Source must differ from output paths.')
    with args.source.open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src)
        missing = set(CORE + SUPPLEMENTARY) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing source columns: {sorted(missing)}')
        rows = list(reader)
        ids = [r['shedid'] for r in rows]
        assert all(ids) and len(set(ids)) == len(ids), 'Non-unique or blank respondent identifiers'
        for dest, fields in zip(dests, [CORE, SUPPLEMENTARY]):
            with dest.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
            with dest.open(encoding='utf-8', newline='') as f:
                check = csv.DictReader(f)
                assert check.fieldnames == fields
                for i, row in enumerate(check):
                    assert row == {c: rows[i][c] for c in fields}
                assert i + 1 == len(rows)
            print(f'{dest}: {len(rows)} rows, {len(fields)} columns (verified)')
        print(f'Original: {len(rows)} rows, {len(reader.fieldnames)} columns')
        print('Blank predictor/outcome cells:', sum(not r[c].strip() for r in rows for c in PREDICTORS_B + OUTCOMES))
        for c in OUTCOMES:
            print(c, dict(Counter(r[c] for r in rows)))
        print('Panel weight present:', sum(bool(r['panel_weight'].strip()) for r in rows))

if __name__ == '__main__':
    main()
