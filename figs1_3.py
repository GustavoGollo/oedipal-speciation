import os, glob, re
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BASE_DIR = 'resultados_edip'
OUT_FIG1 = 'fig1_metrics.png'
OUT_FIG3 = 'fig3_genetic.png'
MAX_GEN = 2000
WINDOW  = 50


# ------------------------------------------------------------
# Descoberta de pastas e carga
# ------------------------------------------------------------
def _mtime(p):
    try: return os.path.getmtime(p)
    except OSError: return 0


def discover_op_dirs(base_dir):
    found = {}
    for entry in os.listdir(base_dir):
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full): continue
        m = re.search(r'_op([012])\b', entry)
        if not m: continue
        op = m.group(1)
        if op not in found or _mtime(full) > _mtime(found[op]):
            found[op] = full
    return found


def load_metric(run_dir, cond, col):
    files = sorted(glob.glob(os.path.join(run_dir, f'metrics_final_{cond}_*.csv')))
    if not files: return np.array([])
    vals = []
    for f in files:
        df = pd.read_csv(f)
        if col in df.columns and len(df):
            vals.append(float(df[col].iloc[-1]))
    return np.array(vals)


def load_isolation(run_dir, cond):
    files = sorted(glob.glob(os.path.join(run_dir, f'pairs_{cond}_*.csv')))
    vals = []
    for f in files:
        df = pd.read_csv(f)
        if len(df) == 0: continue
        gmax = int(df['gen'].max())
        sub = df[(df['gen'] >= gmax - WINDOW) & (df['gen'] <= gmax)]
        sub = sub[(sub['mother_cluster'] >= 0) & (sub['father_cluster'] >= 0)]
        vals.append(float(sub['same_cluster'].mean()) if len(sub) else 0.0)
    return np.array(vals)


# ------------------------------------------------------------
# Boxplot pareado com jitter e p-valor
# ------------------------------------------------------------
def _box_pair(ax, x, spec, neut, color_spec='C3', color_neut='C0', width=0.34):
    for offset, data, color in [(-width/2, spec, color_spec),
                                (+width/2, neut, color_neut)]:
        if len(data) == 0: continue
        ax.boxplot([data], positions=[x + offset], widths=width,
                   patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=color, alpha=0.5, edgecolor='k'),
                   medianprops=dict(color='k', lw=1.5),
                   whiskerprops=dict(color='k'), capprops=dict(color='k'))
        rng = np.random.default_rng(0)
        jit = rng.normal(0, 0.04, len(data))
        ax.scatter(np.full(len(data), x + offset) + jit, data,
                   s=14, color=color, edgecolor='k', alpha=0.8, zorder=3)


def fig2_metrics(op_dirs, out_path):
    panels = [
        ('n_species_medio', 'Mean number of species',          '(a) Species richness',   load_metric),
        ('var_P_final',     'Final phenotypic variance',       '(b) Phenotypic variance', load_metric),
        (None,              'Proportion of same-cluster matings', '(c) Reproductive isolation', None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=600)
    opt_labels = ['Option 0\n(Mendelian)', 'Option 1\n(Maternal)', 'Option 2\n(Sex-specific)']
    stats_report = {'n_species': {}, 'var_P': {}, 'isolation': {}}

    for ax, (col, ylab, title, loader) in zip(axes, panels):
        ymax = 0
        for i, op in enumerate(('0', '1', '2')):
            run_dir = op_dirs[op]
            if col is None:  # isolamento
                spec = load_isolation(run_dir, 'spec')
                neut = load_isolation(run_dir, 'neutral')
                key = 'isolation'
            else:
                spec = loader(run_dir, 'spec', col)
                neut = loader(run_dir, 'neutral', col)
                key = 'n_species' if col == 'n_species_medio' else 'var_P'

            _box_pair(ax, i, spec, neut)
            if len(spec): ymax = max(ymax, float(spec.max()))
            if len(neut): ymax = max(ymax, float(neut.max()))

            if len(spec) and len(neut):
                U, p = stats.mannwhitneyu(spec, neut, alternative='two-sided')
                stats_report[key][f'op{op}'] = {
                    'spec_mean': float(np.mean(spec)),
                    'spec_sd':   float(np.std(spec, ddof=1)),
                    'neut_mean': float(np.mean(neut)),
                    'neut_sd':   float(np.std(neut, ddof=1)),
                    'U': float(U), 'p': float(p),
                }
        ax.set_xticks(range(3)); ax.set_xticklabels(opt_labels)
        ax.set_ylabel(ylab); ax.set_title(title)
        ax.grid(alpha=0.25, axis='y')
        if ymax > 0: ax.set_ylim(top=ymax * 1.12)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=600)
    plt.close(fig)
    print(f'[ok] Figura 2 salva em {os.path.abspath(out_path)}')
    return stats_report


def fig3_genetic(op_dirs, out_path, op_for_fig='1'):
    run_dir = op_dirs[op_for_fig]
    mat_path = os.path.join(run_dir, 'heatmap_spec.png')
    kin_path = os.path.join(run_dir, 'fig_kinship_heatmap.png')
    if not (os.path.exists(mat_path) and os.path.exists(kin_path)):
        raise FileNotFoundError(
            f'Faltam heatmaps agregados em {run_dir}.\n'
            f'  esperado: {mat_path}\n            {kin_path}\n'
            '  (rode AnalysisEdip.gerar_heatmaps_globais e '
            'gerar_graficos_parentesco nesta pasta.)')
    img_mat = mpimg.imread(mat_path)
    img_kin = mpimg.imread(kin_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=600)
    axes[0].imshow(img_mat); axes[0].axis('off')
    axes[0].set_title('(a) Mating matrix (aggregate, 32 replicates)', fontsize=10)
    axes[1].imshow(img_kin); axes[1].axis('off')
    axes[1].set_title('(b) Kinship heatmap (aggregate, 32 replicates)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=600)
    plt.close(fig)
    print(f'[ok] Figura 3 salva em {os.path.abspath(out_path)}')


# ------------------------------------------------------------
# Relatório de valores para o texto
# ------------------------------------------------------------
def print_report(report, op_dirs):
    print('\n================ VALORES PARA O TEXTO ================\n')
    for key, titulo in [('n_species', 'n_species_medio'),
                        ('var_P',     'var_P_final'),
                        ('isolation', 'same_cluster (últimas 50 ger.)')]:
        print(f'--- {titulo} ---')
        for op in ('0', '1', '2'):
            r = report[key].get(f'op{op}')
            if not r: continue
            print(f'  Opção {op}: spec = {r["spec_mean"]:.2f} ± {r["spec_sd"]:.2f}'
                  f' | neutral = {r["neut_mean"]:.2f} ± {r["neut_sd"]:.2f}'
                  f' | U = {r["U"]:.1f} | p = {r["p"]:.3g}')
        print()

    # fração não atribuída (média das réplicas, última geração coletada)
    print('--- frac_nao_atribuidos (spec, média das réplicas) ---')
    for op in ('0', '1', '2'):
        files = sorted(glob.glob(os.path.join(op_dirs[op],
                                              'metrics_long_spec_*.csv')))
        vals = []
        for f in files:
            df = pd.read_csv(f)
            if 'frac_nao_atribuidos' in df.columns and len(df):
                vals.append(float(df['frac_nao_atribuidos'].iloc[-1]))
        if vals:
            print(f'  Opção {op}: {np.mean(vals)*100:.1f}% '
                  f'(± {np.std(vals, ddof=1)*100:.1f} pp)')
    print('\n======================================================\n')


if __name__ == '__main__':
    op_dirs = discover_op_dirs(BASE_DIR)
    if set(op_dirs.keys()) != {'0', '1', '2'}:
        print(f'[erro] opções encontradas: {sorted(op_dirs)}')
        raise SystemExit(1)
    print('[ok] pastas:')
    for op in ('0', '1', '2'):
        print(f'   op{op}: {op_dirs[op]}')

    report = fig1_metrics(op_dirs, OUT_FIG1)
    fig3_genetic(op_dirs, OUT_FIG3, op_for_fig='1')
    print_report(report, op_dirs)