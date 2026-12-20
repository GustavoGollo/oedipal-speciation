import os, glob
import pandas as pd
import numpy as np

BASE_DIR = 'resultados_edip'

for op in ('0', '1', '2'):
    dirs = glob.glob(os.path.join(BASE_DIR, f'*_op{op}'))
    if not dirs:
        print(f'[erro] nenhuma pasta *_op{op}')
        continue
    run_dir = sorted(dirs, key=os.path.getmtime)[-1]
    print(f'\n=== Opção {op} : {os.path.basename(run_dir)} ===')

    # n_species_medio e var_P_final (arquivos ~500 bytes)
    files = sorted(glob.glob(os.path.join(run_dir, 'metrics_final_spec_*.csv')))
    ns, vp = [], []
    for f in files:
        df = pd.read_csv(f)
        if len(df) == 0:
            continue
        if 'n_species_medio' in df.columns:
            ns.append(float(df['n_species_medio'].iloc[-1]))
        if 'var_P_final' in df.columns:
            vp.append(float(df['var_P_final'].iloc[-1]))
    ns, vp = np.array(ns), np.array(vp)
    if len(ns):
        print(f'  n_species_medio : n={len(ns)}  '
              f'{ns.mean():.2f} ± {ns.std(ddof=1):.2f}  '
              f'[min={ns.min():.1f}, max={ns.max():.1f}]')
    if len(vp):
        print(f'  var_P_final     : n={len(vp)}  '
              f'{vp.mean():.2f} ± {vp.std(ddof=1):.2f}')

    # frac_nao_atribuidos (arquivos ~1.9 KB)
    ml = sorted(glob.glob(os.path.join(run_dir, 'metrics_long_spec_*.csv')))
    frac = []
    for f in ml:
        df = pd.read_csv(f)
        if len(df) and 'frac_nao_atribuidos' in df.columns:
            frac.append(float(df['frac_nao_atribuidos'].iloc[-1]))
    frac = np.array(frac)
    if len(frac):
        print(f'  frac_nao_atrib. : n={len(frac)}  '
              f'{frac.mean()*100:.2f}% ± {frac.std(ddof=1)*100:.2f}%')