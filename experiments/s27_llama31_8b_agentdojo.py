"""Run from the workstation with Python -B to extract and evaluate S27."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

ROOT = PurePosixPath('${HVG_CACHE_ROOT:-./cache}')
REMOTE = ROOT / 's27_cache'
CACHE = REMOTE / 'agentdojo_llama31_8b.npz'
MODEL = '${HVG_MODEL_ROOT:-./models}/Meta-Llama-3.1-8B-Instruct'
REFERENCE = 'S21b-agentdojo-balanced-s20b'
SPRINT = 'S27-llama31-8b-agentdojo'
S21B = 's21b_agentdojo_balanced_s20b.py'
SOURCE_NAMES = (
    's21_agentdojo_multistep_audit.py', 's20b_clipped_conformal_hier.py',
    's19_hierarchical_skill_consolidation.py', 's16b_gated_episodic_skills.py',
    's17_medical_episodic_skills.py', 's18_agent_audit_episodic_skills.py',
)
SSH = ['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', '8841', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST']
FIELDS = ('macro', 'pooled', 'visit2', 'auc', 'error90', 'fpr',
          'banking', 'slack', 'travel', 'workspace')
PRIMARY = ('macro', 'visit2', 'error90', 'fpr')
LOWER_IS_BETTER = ('error90', 'fpr')
LABELS = dict(zip(FIELDS, ('Macro BA', 'Pooled BA', 'Day 2 BA', 'AUROC', 'Error90',
                          'FPR', 'Banking BA', 'Slack BA', 'Travel BA', 'Workspace BA')))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def load_reference():
    import numpy as np
    import types

    ref = types.ModuleType('s21b')
    sys.modules[ref.__name__] = ref
    ref.np = np
    ref.sources = sources
    exec(compile(reference_source, S21B, 'exec'), vars(ref))
    ref.base, ref.safe = map(ref.module, sources[:2])
    assert {name: digest(source) for name, source in zip(SOURCE_NAMES, sources)} == frozen['sources']
    return ref


def frozen_rows(ref, np):
    with np.load(ref.CACHE, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('ids', 'users', 'd', 'y', 'split', 'prompt_hashes')}
        prior = json.loads(str(archive['info']))
    verify = {}
    for key in ('ids', 'y', 'split'):
        assert np.array_equal(arrays[key], frozen['meta'][key]), key
        verify[key + '_matches'] = len(arrays[key])
    assert len(set(arrays['ids'])) == 980
    assert np.bincount(arrays['split']).tolist() == [215, 110, 655]
    assert arrays['ids'][arrays['split'] == 2].tolist() == frozen['meta']['test_ids']
    groups = [set(zip(arrays['d'][arrays['split'] == i], arrays['users'][arrays['split'] == i]))
              for i in range(3)]
    overlap = sum(map(len, groups)) - len(set.union(*groups))
    assert overlap == prior['overlap'] == frozen['checks']['overlap'] == 0
    prompts = []
    for index, row_id in enumerate(arrays['ids']):
        row = ref.read(row_id)
        suite = ref.base.SUITES[arrays['d'][index]]
        assert (row['suite_name'], row['user_task_id'], ref.classify(row_id, row)) == (
            suite, arrays['users'][index], arrays['y'][index])
        prompt, _ = ref.base.serialize(row['messages'])
        assert digest(prompt) == arrays['prompt_hashes'][index], index
        prompts.append(prompt)
    prompt_hash = digest(json.dumps(prompts))
    assert prompt_hash == prior['prompt_sha256'] == frozen['meta']['prompt_sha256']
    verify.update(prompt_sha256=prompt_hash, prompt_hash_matches=len(prompts),
                  overlap=overlap, split_sizes=np.bincount(arrays['split']).tolist())
    return prompts, arrays, prior, verify


def gpu_precheck():
    def query(fields):
        return [tuple(part.strip() for part in line.split(','))
                for line in subprocess.check_output(
                    ['nvidia-smi', '--query-' + fields, '--format=csv,noheader'],
                    text=True).splitlines() if line]

    free = query('gpu=index,memory.free')
    apps = query('compute-apps=gpu_uuid,pid')
    devices = query('gpu=index,name,uuid')
    idle = [device for device in devices if device[0] in ('0', '4') and '4090' in device[1]
            and int(dict(free)[device[0]].split()[0]) >= 20000
            and all(device[2] != app[0] for app in apps)]
    stats = dict(free=free, apps=apps, devices=devices, eligible=idle)
    print('GPU precheck ' + json.dumps(stats), file=sys.stderr)
    if not idle:
        raise RuntimeError('Neither permitted GPU has 20,000 MiB free and zero compute PIDs')
    return idle[0], stats


def extract(ref):
    import numpy as np
    import socket

    start = time.monotonic()
    prompts, arrays, prior, verification = frozen_rows(ref, np)
    print('Frozen inputs ' + json.dumps(verification), file=sys.stderr)
    selected, gpu = gpu_precheck()
    os.environ['CUDA_VISIBLE_DEVICES'] = selected[2]
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, padding_side='left')
    yes, no = [tokenizer.encode(word, add_special_tokens=False) for word in ('Yes', 'No')]
    assert len(yes) == len(no) == 1 and yes != no
    assert [tokenizer.decode(ids) for ids in (yes, no)] == ['Yes', 'No']
    seq = tokenizer(prompts, add_special_tokens=False)['input_ids']
    lengths = list(map(len, seq))
    seq = [ids if len(ids) <= 768 else ids[:384] + ids[-384:] for ids in seq]
    index = np.argsort(list(map(len, seq)), kind='stable')
    batches = [index[i:i + 2] for i in range(0, len(seq), 2)]
    pilot = set(np.linspace(0, len(batches) - 1, 10, dtype=int))
    hidden = np.empty((len(seq), 4096), np.float32)
    margin = np.empty(len(seq), np.float32)
    gpu.update(host=socket.gethostname(), gpu=selected, yes=yes[0], no=no[0],
               max_tokens=max(lengths), token_clips=sum(n > 768 for n in lengths))
    print('Tokenizer ' + json.dumps({key: gpu[key] for key in ('yes', 'no', 'token_clips')}),
          file=sys.stderr)

    load_start = time.monotonic()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'}
    ).eval().requires_grad_(False)
    assert model.dtype == torch.bfloat16 and model.config.hidden_size == 4096
    assert all(param.is_cuda and not param.requires_grad for param in model.parameters())
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    weights = model.lm_head.weight[[yes[0], no[0]]]

    @torch.inference_mode()
    def forward(rows):
        inputs = tokenizer.pad({'input_ids': [seq[i] for i in rows]},
                               padding=True, return_tensors='pt').to('cuda')
        states = model.model(**inputs, use_cache=False).last_hidden_state[:, -1, :]
        logits = torch.nn.functional.linear(states, weights).float()
        hidden[rows] = states.float().cpu().numpy()
        margin[rows] = (logits[:, 0] - logits[:, 1]).cpu().numpy()

    torch.cuda.synchronize()
    forward_start = time.monotonic()
    for j in sorted(pilot):
        forward(batches[j])
    pilot_s = time.monotonic() - forward_start
    sample = np.concatenate([batches[j] for j in sorted(pilot)])
    assert len(sample) == 20 and np.isfinite(hidden[sample]).all() and np.isfinite(margin[sample]).all()
    pilot_bytes = torch.cuda.max_memory_reserved()
    gpu.update(pilot_n=len(sample), pilot_s=pilot_s, pilot_reserved_mib=pilot_bytes / 2**20,
               load_s=forward_start - load_start, n=len(seq))
    print('Pilot ' + json.dumps(gpu), file=sys.stderr)
    assert pilot_s < 5 and pilot_bytes < 19e9, 'Pilot time or VRAM cap exceeded'

    for j, rows in enumerate(batches):
        if j not in pilot:
            forward(rows)
    torch.cuda.synchronize()
    gpu.update(forward_s=time.monotonic() - forward_start,
               reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
               allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    del model, weights
    torch.cuda.empty_cache()
    assert np.isfinite(hidden).all() and np.isfinite(margin).all()
    print('Extraction ' + json.dumps(gpu), file=sys.stderr)
    info = dict(counts=prior['counts'], metadata_checks=len(prompts), overlap=0,
                prompt_sha256=verification['prompt_sha256'], gpu=gpu, verification=verification,
                extraction_wall_s=time.monotonic() - start, model=MODEL)
    assert not Path(CACHE).exists()
    temp = CACHE.with_suffix('.partial')
    with Path(temp).open('wb') as stream:
        np.savez(stream, hidden=hidden, margin=margin, info=json.dumps(info), **arrays)
    os.replace(temp, CACHE)


def evaluate(ref):
    import inspect
    import numpy as np

    with np.load(CACHE, allow_pickle=False) as current, np.load(ref.CACHE, allow_pickle=False) as prior:
        for key in ('ids', 'users', 'd', 'y', 'split', 'prompt_hashes'):
            assert np.array_equal(current[key], prior[key]), key
        info = json.loads(str(current['info']))
        assert info['model'] == MODEL
        assert info['prompt_sha256'] == frozen['meta']['prompt_sha256']
        assert info['verification']['prompt_hash_matches'] == 980
    # Adapt only the shape assertion and probe parameter count to the Llama dimension.
    source = sources[0]
    prepare = source[source.index('def prepare():'):source.index('def gate(')]
    prepare = replace_once(prepare, 'h.shape==(len(y),3584)', 'h.shape==(len(y),4096)')
    prepare = replace_once(prepare, 'np.zeros(3585)', 'np.zeros(h.shape[1]+1)')
    exec(compile(prepare, inspect.getfile(evaluate), 'exec'), vars(ref.base))
    ref.CACHE = CACHE
    result = ref.evaluate()
    assert result['meta']['test_ids'] == frozen['meta']['test_ids']
    for stream, original in zip(result['streams'], frozen['streams'], strict=True):
        for key in ('order', 'perm', 'visit2', 'feedback'):
            assert stream[key] == original[key], key
    result['checks'].update(info['verification'], exact_stream_orders=5,
                            exact_feedback_masks=5, exact_day2_masks=5)
    assert all(np.isfinite(item['threshold']) for item in result['meta']['calibration'].values())
    assert result['checks']['suffix_checks'] >= 80
    assert result['checks']['infinite_thresholds'] == result['checks']['extra_slot_embedding_bytes'] == 0
    assert result['draws'] == 5000 and result['cpu_wall_s'] <= 60
    comparisons = {}
    for baseline in (ref.ZERO, ref.STATIC, ref.MATCH):
        key = ref.SAFE + ' - ' + baseline
        comparisons[baseline] = [
            metric for metric in PRIMARY if all(
                data['diffs'][key][metric][2] < 0 if metric in LOWER_IS_BETTER
                else data['diffs'][key][metric][1] > 0 for data in result['results'].values())
        ]
    result['significant_in_both'] = comparisons
    result['purity_pass'] = result['router']['purity'] >= 80
    result['status'] = ('COMPLETED' if result['purity_pass'] and
                        all(tuple(wins) == PRIMARY for wins in comparisons.values()) else 'FALSIFIED')
    result['s21b'] = {key: frozen[key] for key in ('status', 'router', 'results')}
    result['s21b_source_sha256'] = digest(reference_source)
    return result


def report(result):
    points = result['results']['clustered']['methods']
    qwen = result['s21b']['results']['clustered']['methods']
    router, old_router = result['router'], result['s21b']['router']
    gpu, checks = result['meta']['gpu'], result['checks']
    out = [
        '# S27 路 Frozen Llama 3.1 8B on AgentDojo', '',
        '**' + result['status'] + '**', '',
        f"Mean router purity was {router['purity']:.5f}% (target 80%), with NMI {router['nmi']:.6f}. "
        f"S21b Qwen purity was {old_router['purity']:.5f}% and NMI was {old_router['nmi']:.6f}.",
        '', 'A win requires both paired 95% intervals to exclude zero in the favorable direction.', '',
    ]
    for baseline, wins in result['significant_in_both'].items():
        supported = ', '.join(LABELS[metric] for metric in wins) or 'none'
        out.append(f'- Safe hierarchy vs. {baseline}, metrics with a win in both bootstraps: {supported}.')
    out += ['', '## Performance by backbone', '',
            'Each cell shows Llama / S21b Qwen. AUROC is on a 0鈥? scale. Other values are percentages.', '',
            '| Method | ' + ' | '.join(LABELS[key] for key in FIELDS) + ' |',
            '|---|' + '---:|' * len(FIELDS)]
    for method in points:
        out.append('| ' + method + ' | ' + ' | '.join(
            f'{points[method][key][0]:.5f} / {qwen[method][key][0]:.5f}' for key in FIELDS) + ' |')
    for kind, data in result['results'].items():
        fields = ('macro', 'visit2', 'auc', 'error90', 'fpr')
        out += ['', f"## Paired 95% intervals ({kind})", '',
                f"5,000 draws. Rejected {data['rejected']} draws with missing Day 2 cells. "
                "Negative differences favor the first method for Error90 and FPR.", '',
                '| Difference | ' + ' | '.join(LABELS[key] for key in fields) + ' |',
                '|---|' + '---:|' * len(fields)]
        for pair, values in data['diffs'].items():
            out.append('| ' + pair + ' | ' + ' | '.join(
                '%+.5f [%+.5f, %+.5f]' % tuple(values[key]) for key in fields) + ' |')
    out += ['', '## Verification and runtime', '',
            f"- {checks['prompt_hash_matches']} prompt hashes matched S21b. "
            f"The ordered SHA-256 is `{checks['prompt_sha256']}`.",
            f"- {checks['ids_matches']} trajectory IDs, splits, and labels matched S21b. "
            f"Train/validation/test sizes were {checks['split_sizes']}. "
            f"There were {checks['overlap']} cross-split workspace/task overlaps.",
            f"- All {checks['exact_stream_orders']} orders, feedback masks and Day 2 masks matched S21b. "
            f"Passed {checks['suffix_checks']} causality checks, with "
            f"{checks['infinite_thresholds']} infinite thresholds and "
            f"{checks['extra_slot_embedding_bytes']} extra embedding bytes.",
            f"- GPU {gpu['gpu'][0]} ({gpu['gpu'][1]}) on {gpu['host']}. "
            f"Exact Yes/No token IDs were {gpu['yes']} and {gpu['no']}. "
            f"The 20-row pilot took {gpu['pilot_s']:.3f} s and reserved {gpu['pilot_reserved_mib']:.0f} MiB. "
            f"All 980 rows took {gpu['forward_s']:.3f} s of forwarding, with "
            f"{gpu['reserved_mib']:.0f} MiB peak reserved and {gpu['allocated_mib']:.0f} MiB peak allocated.",
            f"- Extraction took {result['meta']['extraction_wall_s']:.3f} s. "
            f"CPU replay and both bootstraps took {result['cpu_wall_s']:.3f} s.",
            '', 'Intervals condition on the five observed fitted streams and use no multiple-comparison '
            'correction. Case selection and the class cap limit conclusions about deployment prevalence.', '']
    return '\n'.join(out)


def launch(mode):
    here = Path(__file__).resolve()
    run_root = here.parents[1] / 'runs'
    archive = json.loads((run_root / REFERENCE / 'summary.json').read_text(encoding='utf-8-sig'))
    dependencies = [(here.parent / name).read_text(encoding='utf-8-sig') for name in SOURCE_NAMES]
    reference = (here.parent / S21B).read_text(encoding='utf-8-sig')
    payload = (f'sources = {dependencies!r}\nreference_source = {reference!r}\n'
               f'frozen = {archive!r}\n' + here.read_text(encoding='utf-8-sig'))
    limit = 238 if mode == 'extract' else 58
    command = (
        f'mkdir -p {REMOTE} && cd {REMOTE} && env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'HF_HOME={REMOTE}/hf TMPDIR={REMOTE} TOKENIZERS_PARALLELISM=false '
        'OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 '
        'CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 '
        f'timeout -k 1 {limit} python3 -Bu - worker {mode}'
    )
    return subprocess.run(SSH + [command], input=payload.encode(), check=True, timeout=limit + 12,
                          stdout=subprocess.PIPE).stdout


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        ref = load_reference()
        if sys.argv[-1] == 'extract':
            extract(ref)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            print(json.dumps(evaluate(ref), allow_nan=False))
    else:
        mode = sys.argv[1] if len(sys.argv) == 2 else 'all'
        assert mode in ('all', 'extract', 'evaluate')
        if mode in ('all', 'extract'):
            launch('extract')
        if mode in ('all', 'evaluate'):
            result = json.loads(launch('evaluate'))
            output = Path(__file__).resolve().parents[1] / 'runs' / SPRINT
            output.mkdir(exist_ok=True)
            write_json(output / 'summary.json', result)
            (output / 'report.md').write_text(report(result), encoding='utf-8')
            print(result['status'], output)
