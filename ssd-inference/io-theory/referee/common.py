"""Referee: common loading. choices(tie) -> dict name -> (T, 40, 8) int array of chosen experts.
tie rules for equal logits at the 8/9 boundary:
  'low'   stable sort on -logit: lowest expert index wins
  'high'  highest expert index wins
  'apart' np.argpartition(-x, 8)[:8] on float32
  'apartneg' np.argpartition(x, -8)[-8:] on the stored float16
  'asort' np.argsort(x)[-8:] (default quicksort) on stored float16
  'rand'  random among tied (seeded)
"""
import numpy as np, os
D = '/Users/you/locals/results/ssd-research'
GEN_ORDER = ['legal_license', 'chat_explain', 'python_stdlib', 'chat_russian', 'man_tar', 'chat_code',
             'json_config', 'markdown_readme', 'chat_json', 'c_code']
READ6 = ['legal_license', 'python_stdlib', 'man_tar', 'json_config', 'markdown_readme', 'c_code']
L, E, K = 40, 256, 8
_z = None


def logits(nm):
    global _z
    if _z is None:
        _z = np.load(os.path.join(D, 'trace.npz'))
    return _z[nm + '/logits']


def choose(lg, tie='low'):
    if tie == 'low':
        idx = np.argsort(-lg.astype(np.float32), axis=-1, kind='stable')[..., :K]
    elif tie == 'high':
        r = lg[..., ::-1].astype(np.float32)
        idx = (E - 1) - np.argsort(-r, axis=-1, kind='stable')[..., :K]
    elif tie == 'apart':
        idx = np.argpartition(-lg.astype(np.float32), K, axis=-1)[..., :K]
    elif tie == 'apartneg':
        idx = np.argpartition(lg, -K, axis=-1)[..., -K:]
    elif tie == 'asort':
        idx = np.argsort(lg, axis=-1)[..., -K:]
    elif tie == 'rand':
        rng = np.random.default_rng(1)
        x = lg.astype(np.float64) + rng.uniform(0, 1e-6, lg.shape)
        idx = np.argsort(-x, axis=-1)[..., :K]
    else:
        raise ValueError(tie)
    return np.sort(idx, axis=-1).astype(np.int64)


def choices(names, tie='low'):
    return {nm: choose(logits(nm), tie) for nm in names}


def items_concat(names, tie='low'):
    """(T_total, 40, 8) array of item ids layer*256+expert, texts concatenated."""
    ch = choices(names, tie)
    a = np.concatenate([ch[nm] for nm in names], axis=0)
    return a + (np.arange(L) * E)[None, :, None]
