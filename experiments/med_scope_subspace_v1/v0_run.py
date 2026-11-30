"""Run the V0 stages on a common deadline, waiting for publication before evaluation."""
import os
from pathlib import Path
import subprocess
import time

from .g0_t1g import read, save
from .run_s0 import owned_bytes, run_group


CAP = 3_000_000_000
MEMORY = 56_623_104_000
PACKAGE = 'experiments.med_scope_subspace_v1'

def main():
    settings = read('registration.json')
    deadline = settings['deadline']
    os.environ.update(read('context.json'))

    def bounds():
        if time.time() >= deadline - 45 or owned_bytes(Path.cwd()) >= CAP:
            raise TimeoutError('V0 deadline or storage cap reached')

    def wait_for(filename):
        while not Path(filename).is_file():
            bounds()
            time.sleep(30)
        bounds()

    def run(phase, module, args=(), gpu=''):
        bounds()
        threads = '1' if gpu else '4'
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
            os.environ[name] = threads
        run_group(phase,[list(args)],[gpu],deadline,CAP,entrypoint=f'{PACKAGE}.{module}')

    def capture(phase, count):
        gpu = settings['gpu']
        info = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'],text=True)
        save(f'{phase}_runtime.json',dict(outputs=str(Path.cwd().parent),deadline=deadline - 60,
            memory_bytes=MEMORY,max_forwards=count,max_generations=0))
        if int(info.strip()) * 1024**2 < MEMORY:
            raise RuntimeError(f'GPU {gpu} has insufficient free memory')
        run(phase,'v0_features',(phase,),gpu)

    wait_for('wording.private.json')
    run('bind','v0_data',('bind',))
    data = read('data_receipt.json')
    capture('train',data['train_rows'])
    run('solve','v0_fisher')
    wait_for('solve_release.json')
    capture('eval',data['evaluation_rows'])
    run('evaluate','v0_eval')
    save('complete.json',dict(allocated_bytes=owned_bytes(Path.cwd()),finished=time.time(),
                              elapsed_seconds=time.time()-settings['started']))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        save('failed.json',dict(error=type(error).__name__,message=str(error),at=time.time()))
        raise
