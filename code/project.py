"""Portable launchers. Import the original training loop only after checking the kit."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
FORMAL = ROOT / 'local_gpu/formal'
sys.path[:0] = [str(FORMAL), str(FORMAL.parent)]
from memory import limits
from archive import ArchiveManager

BASE = FORMAL.parent / 'models/Qwen3-1.7B-Base'
SPLITS = dict(validation='data/validation/c211_validation.jsonl',
              holdout='data/holdout/c211_holdout.jsonl', dev='data/dev.jsonl')


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


FILES = read('configs/resources.json')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(name, expected=None):
    p = Path(name)
    if not p.is_file():
        raise SystemExit(f'Missing {name}. See README and configs/resources.json')
    if digest(p.read_bytes()) != (expected or FILES[name]):
        raise SystemExit(f'SHA-256 mismatch: {name}')
    return p


def call(script, *args):
    subprocess.run([sys.executable, '-X', 'utf8', '-B', script, *args], check=True)


def environment(require_idle=False):
    if sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32:
        raise SystemExit('Use 64-bit Python 3.11')
    print(sys.version)
    for line in Path('requirements.txt').read_text('utf8').splitlines():
        if line and line[0].isalpha():
            name = line.split('=')[0].rstrip('>')
            v = md.version(name)
            print(name, v)
            if '==' in line and line.split('==')[1] != v:
                raise SystemExit('Version mismatch: ' + line)
    import torch
    if torch.version.cuda != '12.6' or not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable or wrong torch build')
    from gpu_guard import smi
    name, total, used = smi('name,memory.total,memory.used')
    cap, start = limits(int(total))
    print(name, 'CUDA', torch.version.cuda, 'MiB total/used/guard/start<', total, used, cap, start)
    if int(used) >= start:
        if require_idle:
            raise SystemExit('Busy GPU. No launch or archive created.')
        print('Busy GPU. Launch blocked until usage falls.')
    return cap, start


def rebuild():
    pool = []
    for version in ('c2_1_1', 'b_v2_0'):
        p = verified(f'data/versions/{version}/train.jsonl')
        pool.extend(json.loads(x) for x in p.read_text('utf8').splitlines())
    for name, indices in read('configs/indices.json').items():
        compact = 'd3_' not in name and 'd4_' not in name
        eol = '\r\n' if 'd6_' in name else '\n'
        body = ''.join(json.dumps({k: pool[i][k] for k in ('id','text_wrong','text_correct')},
                                  ensure_ascii=False, separators=(',', ':') if compact else None)
                       + eol for i in indices).encode()
        if digest(body) != FILES[name]:
            raise ValueError('Rebuild mismatch: ' + name)
        p = Path(name)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('xb') as f:
                f.write(body)
        verified(name)
        print(name, len(indices), 'OK')


def job(config, hardware):
    import cli
    import trainer
    conf = read(config)
    name = conf['train']
    if name in FILES and conf['sha256'] != FILES[name]:
        raise ValueError('Use a new path for a new dataset')
    train = verified(name, conf['sha256'])
    rows = cli.load_rows(train)
    for r in rows:
        x, y = r['text_wrong'], r['text_correct']
        if not 10 <= len(y) <= 80 or len(x) != len(y):
            raise ValueError('Length mismatch: ' + r['id'])
    splits = {}
    for k, f in SPLITS.items():
        custom = conf.get(k) if k != "dev" else None
        path, h = (custom["path"], custom["sha256"]) if custom else (f, FILES[f])
        splits[k] = dict(path=path, n=len(cli.load_rows(verified(path, h))), sha256=h)
    cli.check_eval_leakage(rows, splits)
    c = read('configs/qlora.json')
    epochs = conf['epochs']
    sched = trainer.schedule(len(rows), c['accum'], epochs, c['lr'])
    steps = sched['epoch_end_steps']
    c.update(base_path=str(BASE), epochs=epochs, checkpoint_epochs=list(range(1, epochs+1)),
             checkpoint_steps=steps, validation_nll_steps=[0]+steps, initial_validation_nll_step=0,
             fixed_eval_step=sched['total_steps'], gpu_guard_abort_mib=hardware[0],
             gpu_guard_launch_host_mib_lt=hardware[1])
    for k in ('steps_per_epoch','total_steps','warmup_steps'):
        c[k] = sched[k]
    orders = {str(i): a for i, a in enumerate(trainer.expected_orders(
        [r['id'] for r in rows], c['seed'], epochs), 1)}
    data = dict(**splits, train_n=len(rows), train_sha256=conf['sha256'], epoch_orders=orders,
                epoch_order_sha256={k:digest('\n'.join(a).encode()) for k,a in orders.items()})
    trainer.validate_frozen_config(dict(training=c,data=dict(data,train_local=str(train))))
    arm = Path(config).stem
    print(arm, len(rows), 'unique', len({r['text_correct'] for r in rows}),
          'clean', sum(r['text_wrong']==r['text_correct'] for r in rows), 'steps', steps)
    return dict(schema='formal_train_job_v1', experiment_id=arm, arm=arm,
                training_uid=f"{arm}-{conf['sha256']}-{epochs}", train_file=name,
                data=data, training=c, eval_datasets=splits, purpose=arm)


def prepare(source):
    """Freeze a new reviewed split without overwriting any prior version."""
    import cli
    folder = source.resolve()
    if not folder.is_relative_to(ROOT / "data/custom"):
        raise ValueError("Use data/custom/<version>")
    config = folder / (folder.name + ".json")
    paths = {k:(folder / (k+".jsonl")).relative_to(ROOT).as_posix()
             for k in ("train","validation","holdout")}
    groups = {k:cli.load_rows(Path(p)) for k,p in paths.items()}
    checked = {"dev":dict(path=str(verified(SPLITS["dev"])))}
    for k in ("validation","holdout","train"):
        cli.check_eval_leakage(groups[k], checked)
        seen = set()
        for r in groups[k]:
            x,y = r["text_wrong"],r["text_correct"]
            if not 10 <= len(y) <= 80 or len(x)!=len(y) or (x,y) in seen:
                raise ValueError("Length or duplicate: "+r["id"])
            seen.add((x,y))
        checked[k] = dict(path=paths[k],sha256=digest(Path(paths[k]).read_bytes()))
    obj = dict(train=paths["train"],epochs=3,sha256=checked["train"]["sha256"],
               validation=checked["validation"],holdout=checked["holdout"])
    with config.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
    print(config)


def smoke():
    from trainer import validate_frozen_config, expected_orders, schedule
    from cli import load_rows, check_eval_leakage
    p = Path('tests/sample.jsonl')
    rows = load_rows(p)
    c = read('configs/qlora.json')
    c.update(epochs=3)
    plan = schedule(len(rows), 8, 3, c['lr'])
    for k in ('steps_per_epoch','total_steps','warmup_steps'):
        c[k] = plan[k]
    orders = {str(i):a for i,a in enumerate(expected_orders([r['id'] for r in rows],c['seed'],3),1)}
    validate_frozen_config(dict(training=c,data=dict(train_local=str(p),train_n=len(rows),
        epoch_orders=orders,epoch_order_sha256={k:digest('\n'.join(a).encode()) for k,a in orders.items()})))
    try:
        check_eval_leakage(rows, {'collision':dict(path=str(p))})
    except RuntimeError as e:
        if 'leakage refused' not in str(e):
            raise
    else:
        raise AssertionError('Leakage not detected')
    with tempfile.TemporaryDirectory() as d:
        m = ArchiveManager(Path(d))
        m.ensure_registry()
        for n in [11,12]:
            if m.allocate(uid=str(n), experiment_id='test')['sequence'] != n:
                raise AssertionError('Bad sequence')
    print('Smoke OK: synthetic rows, leakage rejection, archive 11/12', limits(6144), limits(8188))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('action', choices=['train','evaluate','build_data','check_env','download_model','smoke','import','verify'])
    parser.add_argument('--config', default='configs/D4.json')
    parser.add_argument('--adapter', default='adapters/D4_step192')
    parser.add_argument('--split', choices=SPLITS, default='validation')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--resume')
    parser.add_argument('--restart',action='store_true')
    parser.add_argument('--low', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--execute', action='store_true')
    a = parser.parse_args()
    os.environ['CSC_LOW'] = '1' if a.low else '0'
    if a.action == 'check_env':
        environment()
        return
    if a.action in ('import','verify'):
        for name in FILES:
            if a.action == 'import':
                if not a.source:
                    parser.error('--source required')
                src = a.source / name
                if not src.is_file():
                    continue
                verified(src, FILES[name])
                dest = Path(name)
                if not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as f:
                        f.write(src.read_bytes())
            verified(name)
        print('Verified available resources' if a.action=='import' else 'All resources verified')
        return
    if a.action=='build_data':
        if a.source:
            prepare(a.source)
        else:
            rebuild()
        return
    if a.action=='smoke':
        smoke()
        return
    verified('qlora_eval/eval_qlora.py')
    if a.action=='download_model':
        call('local_gpu/download_model.py')
        return
    import cli
    from audit import ev
    run = a.execute and not a.dry_run
    hardware = environment(require_idle=True) if run else (None,None)
    if run:
        ev.check_base_model(BASE)
    if a.action=='train':
        task = job(a.config, hardware)
        if not run:
            with tempfile.TemporaryDirectory() as d:
                test_job = Path(d) / "dry.json"
                test_job.write_text(json.dumps(task),encoding="utf8")
                call(FORMAL/"cli.py","train","--job",test_job,"--dry-run")
            print('Dry run. No GPU or archive allocated.')
            return
        work = ROOT/'local_gpu/jobs'
        work.mkdir(parents=True,exist_ok=True)
        p = work/(uuid.uuid4().hex+'.json')
        p.write_text(json.dumps(task, ensure_ascii=False, indent=2),encoding='utf8')
        args = ['train','--job',p]
        if a.restart and a.resume:
            parser.error("Choose restart or resume")
        if a.restart:
            args.append("--restart")
        if a.resume:
            args.extend(['--resume-archive',a.resume])
        call(FORMAL/'cli.py',*args)
    else:
        adapter = Path(a.adapter).resolve()
        for f in ['adapter_config.json','adapter_model.safetensors']:
            p = adapter/f
            if p.is_relative_to(ROOT/'adapters'):
                verified(p.relative_to(ROOT).as_posix())
        ev.validate_adapter(adapter)
        override = read(a.config).get(a.split) if a.split != "dev" else None
        data = verified(override["path"], override["sha256"]) if override else verified(SPLITS[a.split])
        print('Official evaluation',adapter,a.split,len(cli.load_rows(data)))
        if not run:
            call('qlora_eval/eval_qlora.py', '--base_model', BASE, '--data', data,
                 '--adapter', adapter, '--output_dir', ROOT/'scratch', '--limit', '0', '--help')
            print('Dry run. No inference.')
            return
        out = ROOT/'local_gpu/evaluations'/adapter.parent.name/adapter.name/a.split/uuid.uuid4().hex
        out.mkdir(parents=True)
        print(out,flush=True)
        call(FORMAL/'gpu_guard.py',out,'eval','--adapter',adapter,'--data',data)


if __name__ == '__main__':
    main()
