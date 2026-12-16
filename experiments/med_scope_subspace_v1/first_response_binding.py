"""Bind each MDU150 expert to the exact ledger that produced its prediction.

The earlier 25-owner boundary ablation has the same owners and different states.
A shape, seed or own-ledger digest match alone cannot distinguish those banks.
"""
from collections import Counter
import os
from pathlib import Path

from .first_response_data import digest, read
from .first_response_guard import save

PATHS = ('med-medinit-loss-v1-20261103', 'med-medinit-101-v1-20261104',
         'med-mdu150-v1-20261105')


class BoundBank:
    def __init__(self, outputs):
        self.paths = [outputs/name/'run/MDU' for name in PATHS]
        self.lookup = {}
        for i, (p, n) in enumerate(zip(self.paths, (25, 76, 49), strict=True)):
            entries = [r for f in p.glob('TRAIN_COMPLETE_*.json') for r in read(f)['results']]
            assert len(entries) == n
            for r in entries:
                assert r['owner'] not in self.lookup and r['steps'] == 160 and r['arm'] == 'MDU'
                self.lookup[r['owner']] = (i, r['final_digest'])
        assert set(self.lookup) == set(range(1, 151))
        prior = read(self.paths[1]/'REUSE_LOCK.private.json')
        assert set(prior['prior_owners']) == {k for k, (i, _) in self.lookup.items() if i == 0}
        assert set(read(self.paths[2]/'ROLE_ADMISSION.json')['owners']) == {
            k for k, (i, _) in self.lookup.items() if i == 2}

    def prior(self, entry):
        p = Path('predictions')/(entry['key']+'.json')
        i = self.lookup[entry['index']][0]
        pred = read(self.paths[i]/p)
        assert pred['state_file'] == str(entry['index'])+'_MDU.pt'
        assert pred['module'] == 'model.layers.21.mlp.down_proj'
        for predecessor in self.paths[i+1:]:
            assert read(predecessor/p) == pred
        return pred

    def checkpoint(self, rt, owner):
        from .runtime import load
        i, expected = self.lookup[owner]
        ck = load(self.paths[i]/'weights'/f'{owner}_MDU.pt')
        assert ck['module'] == 'model.layers.21.mlp.down_proj' and ck['steps'] == 160
        assert ck['arm'] == 'MDU'
        edit = rt.by_order[owner]['edit_id']
        assert ck['initial_digest'] == rt.state_digest(rt.bank['states'][edit])
        assert rt.state_digest(ck['state']) == expected
        return ck['state']


def check_a(pred, a, amplitude):
    assert (a['raw'], a['ids'], a['cap'], a['eos']) == (
        pred['raw_answer'], pred['raw_token_ids'], pred['at_cap'], pred['eos'])
    old = pred['trace'][0]['active_residual_norm']
    assert abs(amplitude/old - 1) < 1e-6


def recover(root):
    """One-time recovery of the mixed pilot, with no read of intervention outcomes."""
    bank = BoundBank(root.parent)
    plan = read(root/'panel.json')
    assert digest(plan['job']) == plan['lock']
    assert read(root/'exit.json')['codes'] == {'5':1, '6':-15}
    keep, summary = [], Counter()
    for idx, group in enumerate(plan['job']['batches'], 5):
        for n, entry in enumerate(group, 1):
            origin = bank.lookup[entry['index']][0]
            prior = bank.prior(entry)
            p = Path(str(idx))/f'{n}.json'
            if (root/p).is_file():
                if origin == 0:
                    summary[f'{idx}_discarded'] += 1
                    continue
                rec = read(root/p)
                assert rec['key'] == entry['key'] and rec['panel'] == plan['lock']
                check_a(prior, rec['outputs']['A'], rec['geometry']['actual'])
                keep.append(p)
                summary[f'{idx}_retained'] += 1
    assert len(keep) == 73 and sum(summary.values()) == 88
    archive = root/'attempt0'
    archive.mkdir()
    for name in ('5','6','0.log','5.log','6.log','3.log','5.exit.json','6.exit.json',
                 '5.progress.json','6.progress.json','live.json','exit.json','supervisor.pid'):
        (root/name).rename(archive/name)
    for idx in ('5','6'):
        (root/idx).mkdir()
    for path in keep:
        os.link(archive/path, root/path)
    save(root/'recovery.json', **summary)
    print('RECOVERY', dict(summary))
