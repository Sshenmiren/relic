import sys, json
sys.path.insert(0, '/home/claude/bt')
from backtest.data import load
from backtest import latency_eval as E
d = load(sys.argv[1], sys.argv[2])
per, names = E.run(d)
s = E.summarize(per, names)
json.dump(s, open(sys.argv[3], 'w'), ensure_ascii=False, indent=1)
for n, v in s['models'].items():
    print(n, json.dumps({k: (x['log_score'], x['cov80']) for k, x in v['strata'].items()}, ensure_ascii=False))
    print('   cal', {k: (c['mean_pred'], c['observed'], c['ece']) for k, c in v['calibration'].items()})
print(s['n'], s['by_outcome'])
