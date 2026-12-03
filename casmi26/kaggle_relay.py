import glob, os, shutil, json
out = '/kaggle/working'
man = []
for p in sorted(glob.glob('/kaggle/input/**/*', recursive=True)):
    if os.path.isfile(p):
        man.append((p, os.path.getsize(p)))
open(f'{out}/manifest.tsv', 'w').write('\n'.join(f'{s}\t{p}' for p, s in man))
want = ('submission.csv', 'neural_candidate_features.parquet', 'outsider_neural_features.parquet',
        'submission_pipeline.log', 'execution_receipt.json', 'frozen_run_info.json')
for p, s in man:
    b = os.path.basename(p)
    tag = 'p3' if 'pseudo-p3' in p else ('v1' if 'pseudo-v1' in p else None)
    if tag and (b in want or b.endswith('.log') or b.endswith('.txt') and s < 2e6):
        os.makedirs(f'{out}/{tag}', exist_ok=True)
        dst = f'{out}/{tag}/' + p.split(f'pseudo-{tag}/', 1)[-1].replace('/', '__')
        shutil.copy(p, dst)
print(len(man), 'files'); print(open(f'{out}/manifest.tsv').read()[:20000])
