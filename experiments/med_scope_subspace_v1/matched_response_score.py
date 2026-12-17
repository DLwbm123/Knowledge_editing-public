"""Strict scoring of short controlled responses with no model judge."""
import unicodedata

ARMS='ARBKM'
LOCAL=('hold_ind','n5a','n5b')
NEW=('format_native','format_t2g','count','pair','cond')


def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def score(group,answer,ref,other=None):
    text=normalize(answer)
    target=normalize(ref)
    assert target
    if group.startswith('format_'):
        prefix=text.startswith('answer: ')
        rest=text.removeprefix('answer: ')
        return dict(ok=prefix and rest==target,prefix=prefix,content=rest==target)
    if group=='pair':
        label=normalize(other)
        assert label and '|' not in label+target
        pieces=[w.strip() for w in text.split('|')]
        structure=len(pieces)==2
        return dict(ok=pieces==[target,label],structure=structure,
                    first=structure and pieces[0]==target,second=structure and pieces[1]==label)
    if group=='count':
        return dict(ok=text==target,digit=len(text)==1 and text in '0123456789')
    return dict(ok=text==target)


def topology(parent):
    """Only anonymous edit and image indices, no scores."""
    return {str(r['query']):[r['edit'],r['selected_edit'],r['image']]
            for r in parent['events'] if r['group']=='T2G'}
