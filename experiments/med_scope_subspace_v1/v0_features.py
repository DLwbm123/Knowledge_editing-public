"""Extract the eight frozen prompt/image representations without decoding."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from .g0_t1g import digest,read,save


LAYERS=(8,12,16,21,26)
LANGUAGE=tuple(f'L{i}' for i in LAYERS)
VISION=('VC','VP','IK')


def capture(runtime, rows, legacy):
    import torch
    from llava.constants import IMAGE_TOKEN_INDEX

    visual_model=runtime.prefill[2].vision_tower
    clip_layer=visual_model.vision_model.encoder.layers[-2]
    tensors={}
    image_cache={}
    features={key:[] for key in (*LANGUAGE,*VISION)}
    if legacy:
        features['KU']=[]

    def output(name):
        def hook(_module,_args,value):
            tensors[name]=(value[0] if isinstance(value,tuple) else value).detach()
        return hook

    def input(name):
        def hook(_module,args):
            tensors[name]=args[0].detach()
        return hook

    with torch.no_grad(),ExitStack() as hooks:
        for name,index in zip(LANGUAGE,LAYERS,strict=True):
            module=runtime.runtime.get_module(f'model.layers.{index}')
            h=module.register_forward_hook(output(name))
            hooks.callback(h.remove)
        h=clip_layer.register_forward_hook(output('clip'))
        hooks.callback(h.remove)
        h=runtime.runtime.get_module(runtime.routing_layer).register_forward_pre_hook(input('IK'))
        hooks.callback(h.remove)
        if legacy:
            h=runtime.layer.register_forward_pre_hook(input('KU'))
            hooks.callback(h.remove)
        for i,row in enumerate(rows,1):
            tensors.clear()
            runtime.budget()
            with runtime.tokenize_images():
                batch=runtime.runtime.build_question_batch(runtime.record(row))
            assert batch.image_sha256==row['image_sha256']
            inputs=batch.forward_kwargs()
            inputs['inputs_embeds']=inputs['inputs_embeds'].float()
            runtime.forward(inputs)
            for name in (*LANGUAGE,*(['KU'] if legacy else [])):
                x=tensors[name][0,batch.key_token_index].float()
                x=x/(x.square().mean().sqrt()+1e-6)
                features[name].append(x.half().cpu())
            h=row['image_sha256']
            if h not in image_cache:
                image_token,=(batch.raw_input_ids[0]==IMAGE_TOKEN_INDEX).nonzero().flatten().tolist()
                tokens=tensors['IK']
                n=tokens.size(1)-batch.raw_input_ids.size(1)+1
                clip=tensors['clip'][0].float()
                assert clip.shape[-1]==1024 and clip.size(0)>1 and n>1
                image_cache[h]=dict(VC=clip[0].half().cpu(),VP=clip[1:].mean(0).half().cpu(),
                                    IK=tokens[0,image_token:image_token+n].float().mean(0).half().cpu())
            for name in VISION:
                features[name].append(image_cache[h][name])
            if i==1 or i%100==0:
                print('PROGRESS',i,len(rows),flush=True)
    assert runtime.generations==0 and runtime.forwards==len(rows)
    assert all(torch.isfinite(t).all() for values in features.values() for t in values)
    return {key:torch.stack(values) for key,values in features.items()}


def main():
    import torch
    from .runtime import FrozenRuntime

    phase,=sys.argv[1:]
    assert phase in ('train','eval')
    if phase=='eval':
        released=read('solve_release.json')
        assert released['commit'] and released['digest']==digest('solve_receipt.json')
        assert read('solve_receipt.json')['solution']==digest('solve.pt')
    else:
        assert read('registration.json')['commit']
    metadata=f'{phase}.private.json'
    assert digest(metadata)==read('data_receipt.json')['evaluation' if phase=='eval' else phase]
    packaged=read(metadata)
    rows=packaged if phase=='eval' else packaged['rows']
    runtime=FrozenRuntime(Path.cwd(),read(f'{phase}_runtime.json'))
    values=capture(runtime,rows,legacy=phase=='eval')
    filename=f'{phase}.pt'
    with Path(filename).open('xb') as out:
        torch.save(dict(ids=[r['id'] for r in rows],features=values),out)
    save(f'{phase}_features.json',dict(rows=len(rows),feature_dimensions={k:v.size(1) for k,v in values.items()},
         forwards=runtime.forwards,generations=runtime.generations,digest=digest(filename),roster=digest(metadata)))


if __name__=='__main__':
    main()
