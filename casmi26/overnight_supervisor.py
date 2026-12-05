"""Single overnight supervisor for the CASMI26 0.521-fork ablations (the only process allowed to submit).

State: overnight_state.json (resumable). Every PERIOD s: one submissions-list call (+ kernel status for runs without a
submission). Submits a COMPLETE kernel version only after checking the submission history for its exact tag
"[k=<slug> v=<N>]" (so a timed-out submit is never duplicated). Backs off on rate limits; waits for the next UTC day on
the daily cap. Exits (status line on stdout) on any event that needs the operator: new score, kernel error, all done,
or wall budget reached, so the caller is woken and restarts it.
Token: KAGGLE_API_TOKEN from the environment only.
"""
import csv
import datetime as dt
import io
import json
import subprocess
import sys
import time
from pathlib import Path

C = 'enveda-CASMI26-molecule-id-mass-spectra'
STATE = Path(__file__).with_name('overnight_state.json')
PERIOD = 300
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 6600
INIT = {
    'runs': {
        'V66AG':    dict(kernel='casmi26-v66ag-base', version=1, sub='59243028', score='0.517', status='COMPLETE'),
        'AS355':    dict(kernel='casmi26-fork-as355', version=1, sub='59311873'),
        'GLI':      dict(kernel='casmi26-fork-gli', version=1, sub='59313367'),
        'ABL1':     dict(kernel='casmi26-abl-as355-nofusion', version=1, sub='59317895'),
        'ABL2':     dict(kernel='casmi26-abl-v66-fusion', version=1, sub='59317986'),
        'ABL3':     dict(kernel='casmi26-abl-gli-noan2', version=1, sub=None,
                         msg='ABL3: Overlay+GLI with AN2 analog rank-2 insert disabled (AN2_ON=False); inputs pinned = fork 59313367'),
    },
    'log': [],
}


def now():
    return dt.datetime.now(dt.timezone.utc)


def load():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return json.loads(json.dumps(INIT))


def save(s):
    tmp = STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(s, indent=1)); tmp.replace(STATE)


def kg(*args, t=120):
    try:
        r = subprocess.run(['kaggle', *args], capture_output=True, text=True, timeout=t)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -1, 'TIMEOUT'


def limited(out):
    o = out.lower()
    return 'rate limit' in o or '429' in o or 'too many requests' in o


def tag(r):
    return f"[k={r['kernel']} v={r['version']}]"


def main():
    s = load(); t0 = time.time(); backoff = PERIOD; events = []
    while True:
        rc, out = kg('competitions', 'submissions', C, '--csv')
        if limited(out) or rc != 0:
            s['log'].append(f'{now():%H:%M} submissions list failed ({out.strip()[:80]}); backoff {backoff}s')
            save(s); time.sleep(backoff); backoff = min(backoff * 2, 1800); continue
        backoff = PERIOD
        hist = list(csv.DictReader(io.StringIO(out[out.index('ref,'):])))
        byid = {h['ref']: h for h in hist}
        for name, r in s['runs'].items():
            # adopt a submission of this exact version made earlier (e.g. a submit that timed out)
            if r.get('sub') is None and 'msg' in r:
                hit = [h for h in hist if tag(r) in h['description']]
                if hit:
                    r['sub'] = hit[0]['ref']; events.append(f'{name}: found submission {r["sub"]} in history')
            h = byid.get(r.get('sub') or '')
            if h:
                st = h['status'].split('.')[-1]; sc = h['publicScore'] or None
                if sc and r.get('score') != sc:
                    events.append(f'{name}: SCORED {sc} (sub {r["sub"]})')
                if st not in ('PENDING', 'COMPLETE') and r.get('status') != st:
                    events.append(f'{name}: submission {st}')
                r.update(status=st, score=sc)
                continue
            # not submitted: check the commit
            rc, ko = kg('kernels', 'status', f"dhruvjyoti/{r['kernel']}")
            if limited(ko):
                continue
            ks = ko.split('KernelWorkerStatus.')[-1].split('"')[0].strip() if 'KernelWorkerStatus.' in ko else ko.strip()[:60]
            if ks != r.get('commit'):
                s['log'].append(f'{now():%H:%M} {name} v{r["version"]} commit {ks}')
            r['commit'] = ks
            if ks in ('ERROR', 'CANCEL_REQUESTED', 'CANCEL_ACKNOWLEDGED'):
                events.append(f'{name}: commit {ks} (v{r["version"]}) - needs log review')
                continue
            if ks != 'COMPLETE':
                continue
            if r.get('hold'):                 # operator must verify the commit output before the slot is used
                if not r.get('hold_reported'):
                    events.append(f'{name}: commit COMPLETE (v{r["version"]}), held for verification')
                    r['hold_reported'] = True
                continue
            nxt = r.get('next_day')
            if nxt and now().strftime('%Y-%m-%d') < nxt:
                continue
            rc, so = kg('competitions', 'submit', C, '-k', f"dhruvjyoti/{r['kernel']}", '-v', str(r['version']),
                        '-f', 'submission.csv', '-m', f"{r['msg']} {tag(r)}", t=300)
            s['log'].append(f'{now():%H:%M} submit {name} v{r["version"]}: {so.strip()[-160:]}')
            if 'Submission ref:' in so:
                r['sub'] = so.split('Submission ref:')[1].split()[0]; r['status'] = 'PENDING'
                events.append(f'{name}: submitted {r["sub"]}')
            elif 'limit' in so.lower() and 'day' in so.lower():
                r['next_day'] = (now() + dt.timedelta(days=1)).strftime('%Y-%m-%d')
                events.append(f'{name}: daily limit reached, waiting for {r["next_day"]} UTC')
            # anything else (timeout etc.): the history check on the next pass decides; never resubmit blindly
        s['last_pass'] = f'{now():%Y-%m-%d %H:%M:%S}'
        save(s)
        done = all(r.get('score') or r.get('status') in ('ERROR',) for r in s['runs'].values())
        if events or done or time.time() - t0 > BUDGET:
            print(s['last_pass'], 'EVENTS:', '; '.join(events) or ('all done' if done else 'budget reached'))
            for n, r in s['runs'].items():
                print(f"  {n:6s} {r['kernel']} v{r['version']} commit={r.get('commit', '-')} sub={r.get('sub')} "
                      f"status={r.get('status')} score={r.get('score')}")
            return
        time.sleep(PERIOD)


if __name__ == '__main__':
    main()
