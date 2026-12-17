"""First-token gate and train-only image-level calibration. CPU reconstruction needs no torch."""
from collections import defaultdict
import math
from statistics import median

REG='15e99d5cd533f52f11d0c3ba48b2fa9d904e7c4a'
PREVIOUS='aa242f7ba31f616a1fd9502c067bfbe8ee7997ec'
WRAP='Can you determine the answer to the question below from the supplied image? Please give the answer itself.\n'
LIMIT=.001
MOVES=('P','K','L','V','R','T')
SIZES=dict(train=150,policy=3005,decode=3005)


def distribution(xs):
    return dict(n=len(xs),minimum=min(xs),median=median(xs),maximum=max(xs)) if xs else dict(n=0)


def calibrate(records):
    pos=[]
    by=defaultdict(list)
    total=0
    excluded=0
    positive_mismatches=0
    images=set()
    for r in records:
        assert r['image'] is not None and len(r['pos'])==5
        images.add(r['image'])
        for item in r['pos']:
            pos.append(item['cost'])
            positive_mismatches+=int(item['mismatch'])
        for item in r['neg']:
            total+=1
            if item['mismatch']:
                by[r['image']].append(item['cost'])
            else:
                excluded+=1
    neg=[y for xs in by.values() for y in xs]
    assert all(math.isfinite(x) for x in pos+neg)
    centers=[median(xs) for xs in by.values()]
    l=max(0.,max(pos))
    h=median(centers) if centers else None
    theta=(h+l)/2 if h is not None and h>l else None
    return dict(l=l,h=h,theta=theta,n_images=len(images),positive=distribution(pos),
                negative=distribution(neg),image_medians=distribution(centers),negative_total=total,
                negative_already=excluded,positive_mismatches=positive_mismatches)
