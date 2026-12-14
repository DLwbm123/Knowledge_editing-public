"""Directional support for a single pre-decode routing decision.

The input is a feature vector. No question types, strings, paths, outputs or
identifiers are arguments of the decision rule. All solves are small FP64
systems on the CPU. Each nonnegative support has at most eight generators.
"""
import torch

RIDGE = 1.e-4
GROUPS = ('P', 'I', 'D', 'B')
COUNTS = (7, 6, 8, 1)
RULES = ('centered', 'original', 'raw', 'nearest')


def unit(x):
    x = x.double()
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    assert torch.isfinite(length).all()
    return x / torch.where(length > 0, length, torch.ones_like(length))


class Cone:
    """Cache inverse Gram blocks for all faces, including the origin."""

    def __init__(self, directions):
        d = self.rows = unit(directions.cpu())
        n = len(d)
        assert d.ndim == 2 and 1 <= n <= 8
        eye = torch.eye(n, dtype=d.dtype)
        gram = self.gram = d @ d.T + RIDGE * eye
        use = ((torch.arange(1 << n)[:, None] >> torch.arange(n)) & 1).bool()
        pairs = use[:, :, None] & use[:, None, :]
        restricted = torch.where(pairs, gram, eye)
        # Off-face coordinates form an identity block and are then zeroed.
        self.inverse = torch.cholesky_inverse(torch.linalg.cholesky(restricted)) * pairs

    def scores(self, z):
        """Return joint and best single-generator scores with a KKT certificate."""
        k = self.rows @ z
        w = self.inverse @ k
        feasible = w.amin(dim=1) >= -1.e-12
        w = w[feasible].clamp_min(0.)
        values = ((2 * k - w @ self.gram) * w).sum(1)
        j = int(values.argmax())
        coeff = w[j]
        gradient = self.gram @ coeff - k
        kkt = max(float((-gradient).clamp_min(0).max()),
                  float((coeff * gradient).abs().max()))
        best = float(values[j])
        one = float((k.clamp_min(0).square() / self.gram.diag()).max())
        assert kkt <= 1.e-8 and 0 <= one <= best + 1.e-10 and 0 <= best <= 1+1.e-10
        return best, one, kkt


def winner(scores):
    assert len(scores) == len(GROUPS)
    # For exactly equal scores, prefer B, D, I, then P.
    j = max(range(4), key=lambda a: (scores[a], a))
    return GROUPS[j]


def training_blocks(raw, background, similar):
    """Original 22 examples. H supplies different images, O supplies all means."""
    assert len(raw) == 14 and background.shape[:2] == (12, 4) and similar.shape[:2] == (2, 4)
    x = raw.double()
    o, h = background.double(), similar.double()
    mean = o.mean(1)
    pos = [0,1,2,3,4,5,12]
    mu = [0,1,2,3,4,5,0]
    same = slice(6,12)
    swap_mu = mean[[0,5]].unsqueeze(1)
    blocks = {
        'p': x[pos] - mean[mu],
        'i': x[same] - mean[same],
        'd': (h - swap_mu).flatten(0,1),
        'b': x[13:14] - mean[0],
        'old': (o[[0,5]] - swap_mu).flatten(0,1),
        'raw_p': x[pos],
        'raw_i': x[same],
        'raw_d': h.flatten(0,1),
        'raw_b': x[13:14],
    }
    assert tuple(map(len, blocks.values())) == COUNTS + (8,) + COUNTS
    return blocks


class Scope:
    def __init__(self, blocks):
        self.regions = {k: Cone(v) for k,v in blocks.items()}

    def decide(self, x, mean):
        """No reference continuation is needed. A tie at zero returns Base."""
        assert x.ndim == 1 and x.shape == mean.shape
        raw = unit(x)
        z = unit(x.double() - mean.double())
        measures = {k: fn.scores(raw if k.startswith('raw_') else z)
                    for k,fn in self.regions.items()}
        def group(keys, col=0):
            return [measures[k][col] for k in keys]
        scores = dict(centered=group('pidb'),
                      original=group(['p','i','old','b']),
                      raw=group(['raw_'+k for k in 'pidb']),
                      nearest=group('pidb',1))
        return dict(scores=scores, routes={k:winner(v) for k,v in scores.items()},
                    kkt=max(r[2] for r in measures.values()))
