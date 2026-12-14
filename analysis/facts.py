import pandas as pd, glob
d=pd.read_csv('results/results/per_run.csv')
print(d.groupby('arm')[['epochs','patience','n_train_orig','n_rfs_extra','n_cp','n_val','n_test','n_dras']].mean().round(1).to_string())
print('job hours',d.total_seconds.sum()/3600, d.groupby(['rep','fold']).n_rare_present.first().tolist())
for a in ('A2','A7'):
    print(a,[len(pd.read_csv(p)) for p in sorted(glob.glob(f'results/results/runs/{a}_r*_f*/train_results.csv'))])
