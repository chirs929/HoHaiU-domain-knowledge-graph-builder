"""Read a user-supplied numeric export and fit measured descending branches."""
import csv
from collections import defaultdict
from statistics import linear_regression
from pathlib import Path
import argparse
from math import isfinite

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    args=parser.parse_args()
    groups=defaultdict(list)
    keys=['time_min','ns_g','op_g','wb']
    with args.csv.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            start=float(row['time_min'])*60
            elapsed=float(row['elapsed_s'])
            rate=float(row['shear_rate_s_inv'])
            stress=float(row['shear_stress_Pa'])
            if not all(map(isfinite,[rate,stress,elapsed,start])):
                raise ValueError('Nonfinite value')
            key=tuple(row[k] for k in keys)
            sample=groups[key]
            if start+60 < elapsed <= start+120 and 20<=rate<=80:
                sample.append((rate,stress))
    out=Path(__file__).resolve().parents[1]/'results'
    out.mkdir(exist_ok=True)
    with (out/'bingham.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(keys+['n','yield_stress_Pa','plastic_viscosity_Pa_s'])
        for key,values in groups.items():
            if len(set(x for x,y in values))<2:
                raise ValueError('Insufficient distinct rates at '+repr(key))
            fit=linear_regression(*zip(*values))
            writer.writerow([*key,len(values),fit.intercept,fit.slope])
    print(len(groups),'branches fitted')

if __name__=='__main__':
    main()
