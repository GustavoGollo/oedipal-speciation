import os, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = 'resultados_edip'
OUT_PATH = 'fig2_pca.png'


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0


def discover_op_dirs(base_dir):
    """Encontra a pasta mais recente para cada sufixo _op0, _op1, _op2."""
    found = {}
    for entry in os.listdir(base_dir):
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full):
            continue
        m = re.search(r'_op([012])\b', entry)
        if not m:
            continue
        op = m.group(1)
        if op not in found or _mtime(full) > _mtime(found[op]):
            found[op] = full
    return found


def find_geno_and_seed(run_dir, cond='spec', prefer_seed=1):
    preferred = os.path.join(run_dir, f'geno_final_{cond}_{prefer_seed}.npz')
    if os.path.exists(preferred):
        return preferred, prefer_seed
    matches = sorted(glob.glob(os.path.join(run_dir,
                                             f'geno_final_{cond}_*.npz')))
    if not matches:
        raise FileNotFoundError(
            f'Nenhum geno_final_{cond}_*.npz em:\n  {run_dir}\n'
            + 'Conteúdo:\n'
            + '\n'.join('    ' + f for f in os.listdir(run_dir)[:30])
        )
    fname = os.path.basename(matches[0])
    seed = int(fname.rsplit('_', 1)[1].split('.')[0])
    return matches[0], seed


def load_pca_data(run_dir, cond='spec', prefer_seed=1):
    geno_path, seed = find_geno_and_seed(run_dir, cond, prefer_seed)
    ind_path = os.path.join(run_dir, f'ind_{cond}_{seed}.csv')
    if not os.path.exists(ind_path):
        raise FileNotFoundError(f'Indivíduos não encontrados: {ind_path}')
    with np.load(geno_path) as z:
        P = np.concatenate([z['P_f'], z['P_m']], axis=0).astype(np.float32)
        uids = np.concatenate([z['uids_f'], z['uids_m']])
    df = pd.read_csv(ind_path)
    df_final = df[df['gen'] == df['gen'].max()]
    cmap = dict(zip(df_final['uid'], df_final['cluster']))
    clusters = np.array([cmap.get(int(u), -1) for u in uids])
    return P, clusters, seed


def pca_2d(P):
    Pc = P - P.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Pc, full_matrices=False)
    return U[:, :2] * S[:2]


def make_fig(run_dirs, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=600)
    titles = ['(a) Option 0 — Mendelian control',
              '(b) Option 1 — Maternal imprint',
              '(c) Option 2 — Sex-specific imprint']
    cmap = plt.get_cmap('tab20')
    for ax, run_dir, title in zip(axes, run_dirs, titles):
        print(f'[lendo] {run_dir}')
        P, clusters, seed = load_pca_data(run_dir)
        proj = pca_2d(P)
        n_assigned = int(np.sum(clusters >= 0))
        print(f'   seed={seed} | {len(P)} ind | {n_assigned} em clusters '
              f'| {len(P)-n_assigned} cinza')
        for c in np.unique(clusters):
            mask = clusters == c
            if c == -1:
                ax.scatter(proj[mask, 0], proj[mask, 1], s=4,
                           alpha=0.18, color='lightgray')
            else:
                ax.scatter(proj[mask, 0], proj[mask, 1], s=8,
                           alpha=0.7, color=cmap(int(c) % 20))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=600)
    plt.close(fig)
    print(f'[ok] figura salva em {os.path.abspath(out_path)}')


if __name__ == '__main__':
    found = discover_op_dirs(BASE_DIR)
    if set(found.keys()) != {'0', '1', '2'}:
        print(f'[erro] opções encontradas em {BASE_DIR}: {sorted(found)}')
        raise SystemExit(1)
    print('[ok] pastas:')
    for op in ('0', '1', '2'):
        print(f'   op{op}: {found[op]}')
    make_fig([found['0'], found['1'], found['2']], OUT_PATH)