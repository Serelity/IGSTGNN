"""Contra Costa: how does access to other sites change forecasts?"""
import argparse
import os
from pathlib import Path
import time
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from experiments.chronological.original_igstgnn_runtime import configure_runtime, run_lock
from experiments.pase_deviation.objective import direction_groups
from experiments.position_state_gw16.common import (
    atomic_save, digest_json, load_state, read_json, require, sha256, tensor_tree_hash, write_json)
from probe import BASE, EXTRA, LOSS, Probe, objective
from region_data import load, peer_history
from report import report

HERE = Path(__file__).resolve().parent
BATCH, EPOCHS = 64, 100


def make(data, arm, seed):
    torch.manual_seed(seed)
    return Probe(arm, data.geo.nodes, data.mean, data.std).to(data.x.device)


def batch(data, ids):
    i = torch.as_tensor(ids, device=data.x.device)
    return data.x[i], data.time[i], data.peers[i], data.y[i, ..., None]


def check(data, seed):
    for ids, expected in [(data.train, (230476,633523)), (data.val, (51342,128729))]:
        counts = torch.zeros(2, device=data.x.device, dtype=torch.long)
        for start in range(0, len(ids), BATCH):
            x, _, _, y = batch(data, ids[start:start+BATCH])
            labels = direction_groups(x[..., None], y, data.geo)[0][:, -1]
            counts += torch.stack([(labels<0).sum(), (labels>0).sum()])
        require(tuple(counts.tolist()) == expected, 'Opposite/same group count differs from audit')
        print(f'n={len(ids)} opposite={expected[0]} same={expected[1]}')

    x, t, r, y = batch(data, data.train[:BATCH])
    ref = None
    for arm in BASE + EXTRA:
        model = make(data, arm, seed)
        before = tensor_tree_hash(model.state_dict())
        p = model(x, t, r)
        if ref is None:
            ref = p.detach()
        require(torch.equal(ref, p), 'Initial predictions differ')
        loss = objective(arm, p, x, y, data.geo)
        loss.backward()
        context = model.context.weight.grad
        require((context is None if arm == 'SITE' else context is not None and context.abs().max() > 0),
                'Unexpected context gradient')
        require(all(w.grad is not None and torch.isfinite(w.grad).all()
                    for k,w in model.named_parameters() if not (arm == 'SITE' and k == 'context.weight')),
                'Missing or non-finite gradient')
        require(tensor_tree_hash(model.state_dict()) == before, 'Preflight changed weights')
        active = sum(w.numel() for w in model.parameters() if w.grad is not None)
        print(f'{arm} active_parameters={active} loss={loss.item():.5f}')
    print('PASE_REGION_CHECK_OK optimizer_steps=0')


@torch.no_grad()
def predict(model, data):
    model.eval()
    pieces = []
    for start in range(0, len(data.val), BATCH):
        x, t, r, _ = batch(data, data.val[start:start+BATCH])
        pieces.append(model(x,t,r))
    p = torch.cat(pieces)
    y = data.y[torch.as_tensor(data.val, device=p.device), ..., None]
    require(torch.isfinite(p).all(), 'Non-finite validation output')
    score = (p.double()-y).abs()[y > LOSS['target_minimum']].mean().item()
    return score, p


def fit(root, data, arm, seed, identity, epochs=EPOCHS):
    model = make(data, arm, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [40,70,90], gamma=.5)
    path = root/(arm+'.pt')
    token = digest_json([identity, arm, tensor_tree_hash(model.state_dict())])
    history, weights, best = [], None, None
    if path.exists():
        state = load_state(path)
        require(state['token'] == token, 'Checkpoint configuration mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history, best, weights = state['history'], state['best'], state['weights']
        print(f'{arm} restored epoch={len(history)-1}')
    # No dropout or stochastic layers. The sample order is a pure function of seed and epoch.
    for epoch in range(len(history), epochs+1):
        started = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        order = data.train
        if epoch:
            model.train()
            order = np.random.RandomState((seed+1009*epoch) % 2**32).permutation(data.train)
            for start in range(0, len(order), BATCH):
                x, t, r, y = batch(data, order[start:start+BATCH])
                optimizer.zero_grad(set_to_none=True)
                loss = objective(arm, model(x,t,r), x, y, data.geo)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            scheduler.step()
        mae, _ = predict(model, data)
        if best is None or mae < history[best]['mae']:
            best = epoch
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        seconds = time.perf_counter()-started
        history.append(dict(epoch=epoch, mae=mae, lr=lr, seconds=seconds, order=tensor_tree_hash(order)))
        atomic_save(path, dict(token=token, model=model.state_dict(), optimizer=optimizer.state_dict(),
                               scheduler=scheduler.state_dict(), weights=weights, best=best, history=history))
        print(f'{arm} epoch={epoch}/{epochs} val_mae={mae:.6f} best={best} seconds={seconds:.2f}')
    model.load_state_dict(weights)
    score, pred = predict(model, data)
    require(abs(score-history[best]['mae']) < 1e-5, 'Checkpoint replay mismatch')
    return history, history[best], pred.cpu().numpy()


def run(stage, data, env, root):
    seed = env['seed']
    sources = {p.relative_to(HERE).as_posix():sha256(p)
               for p in [*HERE.glob('*.py'), *(HERE/'experiments').rglob('*.py')]}
    identity = dict(data=data.info, runtime=env, sources=sources, batch=BATCH, epochs=EPOCHS,
                    selection='lowest_validation_pooled_mae_including_epoch0',
                    base=BASE, extra=EXTRA, loss=LOSS, dev_weight=.1, event_input=False)
    key = digest_json(identity)
    path = root/'identity.json'
    if path.exists():
        require(digest_json(read_json(path)) == key, 'Changed code, data, or runtime. Keep the original run.')
    else:
        write_json(path, identity)
    if stage == 'dev':
        require((root/'main'/'summary.json').exists() and all((root/(a+'.pt')).exists() for a in BASE),
                'Run main before dev on the same seed')
    out = root/stage
    out.mkdir(exist_ok=True)
    predictions, best, history = {}, {}, {}
    for arm in (BASE if stage == 'main' else BASE+EXTRA):
        history[arm], best[arm], predictions[arm] = fit(root, data, arm, seed, key)
        require([(r['order'], r['lr']) for r in history[arm]] ==
                [(r['order'], r['lr']) for r in history['SITE']], 'Unpaired schedule')
        require(history[arm][0]['mae'] == history['SITE'][0]['mae'], 'Initialization differs')
    write_json(out/'history.json', history)
    report(out, data, predictions, best, seed)
    archive = out/f'region_{stage}_s{seed}.zip'
    with zipfile.ZipFile(archive.with_suffix('.tmp'), 'w', zipfile.ZIP_DEFLATED) as z:
        for item in [path, out/'metrics.csv', out/'comparison.csv', out/'summary.json',
                     out/'history.json', out/'paired_predictions.npz']:
            z.write(item, item.name)
    archive.with_suffix('.tmp').replace(archive)
    print('PASE_REGION_COMPLETE', archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('check','main','dev'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda:0','cpu'), default='cuda:0')
    parser.add_argument('--seed', type=int, default=2025)
    args = parser.parse_args()
    env = configure_runtime(args.device, 3, args.seed)
    print(env)
    data = load(args.data_dir, args.device)
    data.peers = torch.cat([peer_history(x, data.geo, data.mean, data.std) for x in data.x.split(256)])
    check(data, args.seed)
    if args.stage != 'check':
        root = HERE/'runs'/'Contra_Costa'/f's{args.seed}'
        root.mkdir(parents=True, exist_ok=True)
        with run_lock(root):
            run(args.stage, data, env, root)


if __name__ == '__main__':
    main()
