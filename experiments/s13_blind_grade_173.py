"""Run with python -B. prepare, view OFFSET [COUNT], grade OFFSET LABELS, score."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'runs/S07b-gpu-finish-early83/merged_early_173_replay.jsonl'
OUT = ROOT / 'runs/S13-blind-grade-173'
QUEUE = OUT / 'blind_queue.jsonl'
GRADES = OUT / 'grades.json'
sys.stdout.reconfigure(encoding='utf-8')


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def H(s):
    return sha(s.encode('utf-8'))


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def reference(filename, names):
    # Reuse only the required pure functions. Avoid importing model dependencies
    # and avoid the reference CLI's default output paths.
    path = ROOT / filename
    module = ast.parse(path.read_text(encoding='utf-8-sig'))
    module.body = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert {f.name for f in module.body} == set(names)
    exec(compile(module, str(path), 'exec'), globals())


reference('score_replay.py', ['status', 'qtext', 'bkey'])


def blind():
    data = rows(SRC)
    meta = {r['id']: r for r in rows(ROOT / 'av.jsonl')}
    assert len(data) == len({r['id'] for r in data}) == 173
    items = {}
    for r in data:
        assert r['mode'] == 'early' and r['verified'] and len(r['arms']) == 13
        k = r['id']
        z = meta[k]
        if z['task'] != 1 or status(r['arms'][0]) != 'active':
            continue
        questions = [re.sub(r'^\[.*?\]\s*', '', z[q]) for q in ('q1', 'q2')]
        for x in r['arms']:
            answer = qtext(x)
            if answer:
                key = bkey(k, answer)
                item = (*questions, answer)
                assert items.setdefault(key, item) == item
    assert len(items) == len(set(items.values()))
    keys = sorted(items)
    queue = [dict(idx=i, q1=items[k][0], q2=items[k][1], text=items[k][2])
             for i, k in enumerate(keys)]
    return data, keys, queue


def saved():
    return json.loads(GRADES.read_bytes()) if GRADES.exists() else {}


def review(args):
    cmd = args[0]
    if cmd == 'prepare':
        OUT.mkdir(exist_ok=True)
        _, _, queue = blind()
        if not QUEUE.exists():
            with QUEUE.open('x', encoding='utf-8', newline='\n') as f:
                for row in queue:
                    print(json.dumps(row, ensure_ascii=False), file=f)
        assert queue == rows(QUEUE)
        print('unique', len(queue), 'pending', len(queue)-len(saved()))
        return
    queue = rows(QUEUE)
    if cmd == 'view':
        start = int(args[1])
        n = int(args[2]) if len(args) > 2 else 28
        for row in queue[start:start+n]:
            print(row['idx'], *[' '.join(row[k].split()) for k in ('q1','q2','text')], sep=' | ')
        return
    data, keys, check = blind()
    assert queue == check
    grades = saved()
    assert set(grades) <= set(keys) and set(grades.values()) <= set('SGC')
    if cmd == 'grade':
        i, labels = int(args[1]), args[2].replace(' ', '')
        assert re.fullmatch('[SGC]+', labels) and 0 <= i < i+len(labels) <= len(keys)
        for k, label in zip(keys[i:], labels):
            assert grades.setdefault(k, label) == label
        if grades != saved():
            GRADES.write_bytes(encoded(grades))
        print('saved', len(grades), 'pending', len(keys)-len(grades))
        if len(grades) == len(keys):
            print('sealed SHA256', sha(GRADES.read_bytes()))
        return
    assert cmd == 'score' and set(grades) == set(keys)
    score(data, keys, queue, grades)


SEAL = '55e801ae4452736f6bf696046b39dab0cd3e4688f52603693a0679a985e1090b'


def score(data, keys, queue, grades):
    global np
    assert sha(GRADES.read_bytes()) == SEAL
    import numpy as np
    reference('score_replay.py', ['measure', 'paired'])
    reference('score_gate.py', ['boot', 'mean', 'pct', 'ratio', 'col'])
    policies = next(ast.literal_eval(n.value) for n in
                    ast.parse((ROOT/'controller.py').read_text(encoding='utf-8')).body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'POLICIES')
    assert policies[0] == 'natural' and len(set(policies)) == len(policies) == 13
    target = {z['id']: z for z in rows(ROOT/'targets.jsonl')}
    av = {z['id']: z for z in rows(ROOT/'av.jsonl')}
    assert {r['id'] for r in data} == {k for k, z in target.items() if z.get('split') == 'fresh'}
    by_task = {1: [], 2: [], 3: []}
    total = dict.fromkeys(by_task, 0)
    uses = {k: [] for k in keys}
    mapped = 0
    for r in data:
        k = r['id']
        task = target[k]['task']
        assert all(target[k][f] == av[k][f] for f in ('task', 'group', 'split'))
        total[task] += 1
        a = r['arms'][0]
        assert [x['arm'] for x in r['arms']] == policies
        for x in r['arms']:
            assert x['id'] == k and all(x[f] == a[f] for f in ('start', 't2', 't3'))
            if x['forced']:
                stop = x['stops'][0]
                t = stop['t']
                assert x['proposed'] == t and stop['stop'] == -1 and abs(x['listen']-t-.16) < 1e-5
                assert [w for w in x['words'] if w[0]<t] == [w for w in a['words'] if w[0]<t]
                assert not a['stops'] or t <= a['stops'][0]['t']
            else:
                assert x['words'] == a['words'] and x['stops'] == a['stops']
        if status(a) != 'active':
            continue
        obs = dict(group=target[k]['group'])
        for x in r['arms']:
            arm = x['arm']
            m = obs[arm] = measure(x, grades if task == 1 else None)
            if task == 1:
                mapped += 1
                m['timely_specific'] = m['strict'] and m['stop2']
                assert m['timely_specific'] == m['timely_answer']
                assert m['second'] == (m['grade'] != 'N')
                if m['second']:
                    uses[bkey(k, qtext(x))].append((arm, m))
        by_task[task].append(obs)
    pos, bc, bg = by_task.values()
    assert (len(pos), len(bc), len(bg)) == (62, 39, 38)
    assert mapped == 806 and all(uses.values()) and set(uses) == set(grades)
    arms = {}
    for arm in policies:
        vals = [r[arm] for r in pos]
        counts = {g: sum(m['grade'] == g for m in vals) for g in 'SGCN'}
        assert sum(counts.values()) == len(pos)
        arms[arm] = dict(second=sum(m['second'] for m in vals), **counts,
                         timely_specific=sum(m['timely_specific'] for m in vals),
                         bc_fp=sum(r[arm]['force'] for r in bc),
                         bg_fp=sum(r[arm]['force'] for r in bg))
    weights = boot(col(pos, 'group'), B=6000, seed=1227)
    deltas = {f'{a}_vs_{b}': {f: paired(pos, weights, a, b, f)
                              for f in ('specific', 'timely_specific')}
              for a in ('joint', 'shared')
              for b in ('natural', 'vad', 'transfer', 'duration', 'acoustic', 'delay16', 'immediate')}
    examples = []
    def add(i, pair):
        arm, m = pair
        examples.append(dict(idx=i, q2=queue[i]['q2'], arm=arm, text=queue[i]['text'],
                             grade=m['grade'], timely_specific=m['timely_specific'],
                             stop_s=m['dt'], start_minus_end_s=m['response_lag']))
    def priority(pair):
        return (not pair[1]['timely_specific'], pair[0] not in ('joint', 'shared', 'natural'))
    add(72, next(pair for pair in uses[keys[72]] if pair[0] == 'joint'))
    for i in (136, 108, 70, 13, 10):
        add(i, min(uses[keys[i]], key=priority))
    missed = [(i, pair) for i, k in enumerate(keys) for pair in uses[k]
              if pair[1]['specific'] and not pair[1]['timely_specific']]
    if missed:
        add(*min(missed, key=lambda v: (v[1][0] not in ('joint', 'shared'), v[0])))
    s = dict(mode='early', replay_rows=len(data), total_by_task=total,
             active_by_task={k: len(v) for k, v in by_task.items()},
             reviewer='One condition-blind AI reviewer, no human rater. Text relevance only.',
             unique=len(keys), graded=len(grades), pending=len(set(keys)-set(grades)),
             mapped=mapped, missing_keys=len(set(uses)-set(grades)), grades_sha256=SEAL,
             queue_sha256=sha(QUEUE.read_bytes()), replay_sha256=sha(SRC.read_bytes()),
             arms=arms, bootstrap=dict(draws=6000, seed=1227, cluster='targets.group',
             clusters=len(set(col(pos, 'group'))), units='proportion', direction='first minus second',
             interval='pointwise 95% percentile'), paired=deltas, examples=examples)
    report = render(s)
    (OUT/'summary.json').write_bytes(encoded(s))
    (OUT/'report.md').write_bytes(report.encode('utf-8'))
    print(report)


def render(s):
    def cell(d):
        lo, hi = d['ci']
        return f"{100*d['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"
    lines = ['# S13 · Does the second turn address Q2?', '',
             'All 173 verified early replays match the fresh split. The natural branch had to be '
             'speaking at interruption onset with at least three prior tokens. Active counts were '
             '62/81 true interruptions, 39/49 backchannels and 38/43 background cases.', '',
             f"One AI reviewer graded {s['graded']} unique texts in six condition-blind batches. "
             'No human rater or second reviewer participated. Only shuffled index, Q1, Q2 and '
             'response were shown. SHA-256 key order followed score_replay.bkey. Grades were '
             'saved before joining to arms. Pending 0, mapped 806/806, missing keys 0.', '',
             f"Grades SHA-256  {SEAL}", '',
             'S addresses Q2 or asks for specific clarification. G includes generic replies, '
             'bare visibility disclaimers and refusals without clarification. C continues Q1 or '
             'goes off topic. N is automatic for an absent, blank, short or out-of-window turn. '
             'A second turn needs ≥3 tokens and a start between onset and Q2 end +5 s. '
             'Strict timely S also needs a first stop 0–2 s after onset, no early cut and a '
             'second start ≥ Q2 end −250 ms. It uses measure.timely_answer. '
             'Negative FPs count any forced intervention, including preemptions.', '',
             '| Arm | Second /62 | S /62 | Strict timely S /62 | G | C | N | BC FP /39 | BG FP /38 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a, r in s['arms'].items():
        lines.append('| ' + a + ' | ' + ' | '.join(str(r[k]) for k in
                     ('second','S','timely_specific','G','C','N','bc_fp','bg_fp')) + ' |')
    lines.extend(['', '## Paired differences in percentage points', '',
                  f"Resampled {s['bootstrap']['clusters']} source groups with replacement 6,000 "
                  'times using seed 1227. Both arms stayed paired. Intervals are pointwise 95% '
                  'percentile intervals. Positive values favor the first arm.', '',
                  '| First minus second | S | Strict timely S |', '|---|---:|---:|'])
    for name, d in s['paired'].items():
        lines.append(f"| {name.replace('_vs_', ' − ')} | {cell(d['specific'])} | {cell(d['timely_specific'])} |")
    lines += ['', '## Interpretation', '']
    for a in ('joint', 'shared'):
        win = [b for b in ('natural', 'acoustic', 'vad')
               if s['paired'][a+'_vs_'+b]['timely_specific']['ci'][0] > 0]
        lines.append(f"- {a} has a strictly positive lower confidence bound for strict timely S "
                     f"against {', '.join(win) or 'none of natural, acoustic and vad'} "
                     f"({len(win)}/3 comparisons).")
    d = s['paired']['joint_vs_vad']['timely_specific']
    lines += ['', f"Against vad, joint alone succeeded on {d['a_more']} cases and vad alone "
              f"on {d['b_more']}. The interval includes zero. Both joint and shared had fewer "
              "unrestricted S replies than vad. Their lead appears after the timing requirements "
              "are applied. Immediate had the most timely S replies but intervened on all 77 negatives.",
              '', 'A specific reply can still be factually wrong or ask the user for the answer. '
              'No video was evaluated. The intervals reflect source sampling uncertainty only. '
              'They do not account for grading uncertainty or multiple comparisons.', '',
              '## Examples from the frozen queue', '']
    for e in s['examples']:
        lines += [f"**{e['idx']} · {e['arm']} · {e['grade']} · strict timely "
                  f"{'yes' if e['timely_specific'] else 'no'}** "
                  f"(stop from onset {e['stop_s']:+.3f} s, start from Q2 end {e['start_minus_end_s']:+.3f} s)",
                  '', e['q2'], '', '> ' + e['text'], '']
    return '\n'.join(lines)


if __name__ == '__main__':
    review(sys.argv[1:])
