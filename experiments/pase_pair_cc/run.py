"""Run one paired, validation-only compact PASE comparison."""
import argparse
import logging
from pathlib import Path

import torch

from experiments.chronological.original_igstgnn_source import get_original_modules
from experiments.pase_compact_v3.evaluate import evaluation_sources
from experiments.pase_compact_v3.protocol import configuration
from experiments.pase_compact_v3.state import validate_runtime
from experiments.position_state_gw16.common import (
    REPO, digest_json, exclusive_run, read_json, require, runtime, sha256, write_json,
)
from experiments.state_exchange_multidata.data import load_data
from .evaluate import export, run_pair
from .model import ARMS, SEED, check_pair
from .train import LOG

ROOT = REPO/'experiments/chronological_runs/pase_pair_cc/Contra_Costa/s2025'


def register(root, data, config, checks, env):
    sources = evaluation_sources()
    for path in Path(__file__).resolve().parent.glob('*.py'):
        sources[path.relative_to(REPO).as_posix()] = sha256(path)
    protocol = dict(schema='compact_pair_cc_v1', seed=SEED, arms=list(ARMS), config=config,
                    data=data.identity, sources=sources, from_scratch=True, test_evaluated=False,
                    initial_sha256=checks['FULL']['initial_sha256'],
                    selection='min validation pooled MAE over epochs 0..100; first tie',
                    primary='validation native mean of 12 per-lead MAEs')
    run_id = digest_json(protocol)
    path = root/'identity.json'
    if path.exists():
        previous = read_json(path)
        require(previous['run_id'] == digest_json(previous['protocol']) == run_id,
                'Data, initialization, code or protocol changed. Preserve this run.')
        validate_runtime(previous['runtime'], env)
    else:
        require(not any(p.name not in ('active.lock', 'identity.json.tmp') for p in root.iterdir()),
                'Unexpected files without a run identity')
        write_json(path, dict(run_id=run_id, protocol=protocol, runtime=env, checks=checks))
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'run'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    args = parser.parse_args()
    logging.basicConfig(format='%(asctime)s %(message)s', level=logging.INFO)
    LOG.setLevel(logging.INFO)
    require(args.action == 'check' or args.device == 'cuda:0', 'Formal runs require one GPU')
    if args.device == 'cuda:0':
        require(torch.cuda.is_available(), 'Submit a GPU job or use check --device cpu')
    env = runtime(args.device, 3, SEED)
    LOG.info('device=%s torch=%s numpy=%s', env['device_name'], env['torch'], env['numpy'])
    get_original_modules()  # Verify frozen native scoring sources before training.
    require(digest_json(evaluation_sources()) ==
            'e979387ce21178e8fbf736a5fde3f637adcfadbe9f3666c546b0fb58bddc9df5',
            'Expected the original compact v3 source snapshot. Check the branch and line endings.')
    config = configuration('FULL', 'Contra_Costa')
    data = load_data(args.data_dir.resolve(), config, LOG)
    checks = check_pair(data, config, args.device)
    LOG.info('PASE_PAIR_CHECK_OK %s %s', data.identity['loader_batching'], checks)
    if args.action == 'check':
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive_run(ROOT):
        run_id = register(ROOT, data, config, checks, env)
        log = logging.FileHandler(ROOT/'record.log', encoding='utf-8')
        LOG.addHandler(log)
        try:
            run_pair(ROOT, run_id, data, config, args.device, checks)
            LOG.info('PASE_PAIR_CC_COMPLETE %s', export(ROOT))
        finally:
            LOG.removeHandler(log)
            log.close()


if __name__ == '__main__':
    main()
