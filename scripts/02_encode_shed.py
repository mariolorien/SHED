"""Restore official SHED 2025 numeric survey codes from the selected labelled CSV.
State is the sole exception: replace ppstaten with state_id (alphabetical postal
abbreviation index, 1--51). This is a local ID, not the official PPSTATEN code.
No scaling, one-hot encoding, imputation, or row filtering is performed.
Usage: python 02_encode_shed.py 'SHED_2025_selected(1).csv'
"""
import csv
import sys
from collections import Counter
from pathlib import Path
from decimal import Decimal


def codes(labels, start=1):
    return {label: str(i) for i, label in enumerate(labels, start)}

YES_NO = {'No': '0', 'Yes': '1'}
MAPS = {
    'FL0': {**{str(i): str(i) for i in range(1, 10)},
            '0. Not at all willing to take financial risks': '0',
            '10. Very willing to take financial risks': '10'},
    'ppgender': codes(['Male', 'Female']),
    'ppeduc5': codes(['No high school diploma or GED',
        'High school graduate (high school diploma or the equivalent GED)',
        "Some college or Associate's degree", "Bachelor's degree", 'Master’s degree or higher']),
    'ppinc7': codes(['Less than $10,000', '$10,000 to $24,999', '$25,000 to $49,999',
        '$50,000 to $74,999', '$75,000 to $99,999', '$100,000 to $149,999', '$150,000 or more']),
    'ppemploy': codes(['Working full-time', 'Working part-time', 'Not working']),
    'D1I': YES_NO,
    'ppmarit5': codes(['Now married', 'Widowed', 'Divorced', 'Separated', 'Never married']),
    'pprent': codes(['Owned or being bought by you or someone in your household',
        'Rented for cash', 'Occupied without payment of cash rent']),
    'I9': codes(['Roughly the same amount each month', 'Occasionally varies from month to month',
        'Varies quite often from month to month']),
    'I21_a': codes(['Decreased', 'About the same', 'Increased']),
    'ppethm': codes(['White, Non-Hispanic', 'Black, Non-Hispanic', 'Other, Non-Hispanic',
        'Hispanic', '2+ Races, Non-Hispanic']),
    'EF1': YES_NO,
    'I20': codes(['Less than your income', 'The same as your income', 'More than your income']),
    'K21_c': YES_NO,
    'BNPL1': YES_NO,
    'ppreg4': codes(['Northeast', 'Midwest', 'South', 'West']),
    'ppreg9': codes(['New England', 'Mid-Atlantic', 'East-North Central', 'West-North Central',
        'South Atlantic', 'East-South Central', 'West-South Central', 'Mountain', 'Pacific']),
    'ppmsacat': codes(['Non-Metro', 'Metro'], 0),
    'ppstaten': codes('ak al ar az ca co ct dc de fl ga hi ia id il in ks ky la ma md me mi mn mo ms mt nc nd ne nh nj nm nv ny oh ok or pa ri sc sd tn tx ut va vt wa wi wv wy'.split()),
}
TYPE = {**dict.fromkeys(['FL0','ppeduc5','ppinc7','I9','I21_a','I20'], 'ordinal'),
        **dict.fromkeys(['ppgender','D1I','EF1','K21_c','BNPL1','ppmsacat'], 'binary'),
        **dict.fromkeys(['ppemploy','ppmarit5','pprent','ppethm','ppreg4','ppreg9','ppstaten'], 'nominal')}

def main(source):
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
    assert fields and set(MAPS) <= set(fields)
    assert len({r['shedid'] for r in rows}) == len(rows)
    for col, mapping in MAPS.items():
        unknown = set(r[col] for r in rows) - set(mapping) - {''}
        if unknown: raise ValueError(f'{col}: unknown labels {unknown}')
        assert len(set(mapping.values())) == len(mapping)
    output_fields = ['state_id' if c == 'ppstaten' else c for c in fields]
    out = source.parent / 'SHED_2025_numeric.csv'
    with out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=output_fields); writer.writeheader()
        for r in rows:
            result = {('state_id' if c == 'ppstaten' else c): MAPS[c][v] if c in MAPS and v != '' else v for c,v in r.items()}
            for v in result.values():
                if v != '': assert Decimal(v).is_finite()
            writer.writerow(result)
    with out.open(encoding='utf-8', newline='') as f:
        encoded = list(csv.DictReader(f))
    assert len(encoded) == len(rows)
    for c in fields:
        target = 'state_id' if c == 'ppstaten' else c
        mapping = MAPS.get(c)
        reverse = {v:k for k,v in mapping.items()} if mapping else None
        assert all((reverse[b[target]] if reverse and b[target] != '' else b[target]) == a[c] for a,b in zip(rows,encoded)), c
    with (source.parent / 'SHED_2025_encoding_dictionary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f); w.writerow(['source_variable','output_variable','measurement_type','original_label','numeric_code','respondent_count','coding_source'])
        for c, mapping in MAPS.items():
            count = Counter(r[c] for r in rows)
            for label, code in sorted(mapping.items(),key=lambda p:int(p[1])):
                w.writerow([c,'state_id' if c=='ppstaten' else c,TYPE[c],label,code,count[label], 'Local alphabetical state identifier (not official PPSTATEN)' if c=='ppstaten' else '2025 SHED codebook; FL0 endpoints from CSV labels' if c=='FL0' else '2025 SHED codebook'])
    print(f'{len(encoded):,} rows, {len(output_fields)} columns; all nonblank values numeric; exact round-trip validated.')
    print('Missing:', {c:sum(r[c]=='' for r in encoded) for c in output_fields if any(r[c]=='' for r in encoded)})
    print('Output:', out)

if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'SHED_2025_selected.csv'))
