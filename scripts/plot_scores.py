"""Draw docs/img/scores-{light,dark}.png from docs/data/submissions.csv.

Public and private leaderboard score for every Kaggle submission, joined per submission,
with the two final picks ringed and failed runs marked on the baseline.

    uv run --no-project --with matplotlib python scripts/plot_scores.py
"""
import csv
import pathlib
import statistics

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROWS = list(csv.DictReader(open(ROOT / 'docs/data/submissions.csv')))

THEMES = {
    'light': dict(surface='#ffffff', ink='#191919', ink2='#666666', grid='#e7e7e7', axis='#c2c2c2',
                  public='#257de0', private='#f47230', join='#c2c2c2', band='#f4f4f4'),
    'dark': dict(surface='#191919', ink='#efefef', ink2='#9c9c9c', grid='#303030', axis='#474747',
                 public='#338ced', private='#e76624', join='#474747', band='#222222'),
}


def draw(theme: str) -> None:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(11, 4.9), dpi=160)
    fig.patch.set_facecolor(t['surface'])
    ax.set_facecolor(t['surface'])

    # Shade the submissions that used a smaller model than 31B.
    for r in ROWS:
        if r['model'] != '31B':
            n = int(r['n'])
            ax.axvspan(n - 0.5, n + 0.5, color=t['band'], zorder=0, lw=0)
            ax.text(n, 25.3, r['model'], ha='center', va='top', fontsize=8, color=t['ink2'])

    scored = [r for r in ROWS if r['public']]
    for r in scored:
        n, pub, prv = int(r['n']), float(r['public']) * 100, float(r['private']) * 100
        ax.plot([n, n], [pub, prv], color=t['join'], lw=2, zorder=1, solid_capstyle='round')
    xs = [int(r['n']) for r in scored]
    ax.scatter(xs, [float(r['public']) * 100 for r in scored], s=64, color=t['public'],
               edgecolor=t['surface'], linewidth=2, zorder=3, label='Public leaderboard (58 tasks)')
    ax.scatter(xs, [float(r['private']) * 100 for r in scored], s=64, color=t['private'],
               edgecolor=t['surface'], linewidth=2, zorder=3, label='Private leaderboard (final, ~62 tasks)')

    for r in ROWS:
        n = int(r['n'])
        if r['final_pick']:
            prv = float(r['private']) * 100
            ax.scatter([n], [prv], s=230, facecolor='none', edgecolor=t['ink'], linewidth=1.4, zorder=4)
            ax.annotate('final pick', (n, prv), xytext=(0, -20), textcoords='offset points',
                        ha='center', fontsize=8, color=t['ink'])
        if not r['public']:
            ax.scatter([n], [0.8], marker='x', s=40, color=t['ink2'], linewidth=1.6, zorder=3)
    ax.annotate('failed runs', (13.5, 0.8), xytext=(0, 9), textcoords='offset points',
                ha='center', fontsize=8, color=t['ink2'])

    ax.set_xlim(0.3, len(ROWS) + 0.7)
    ax.set_ylim(0, 25.5)
    ax.set_xticks(range(1, len(ROWS) + 1))
    ax.set_xlabel('Submission (in order, 2026-10-19 to 2026-11-30)', color=t['ink2'], fontsize=9)
    ax.set_ylabel('Hidden tasks solved (%)', color=t['ink2'], fontsize=9)
    ax.tick_params(colors=t['ink2'], labelsize=8, length=0)
    ax.grid(axis='y', color=t['grid'], lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(t['axis'])
    leg = ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9, ncol=2,
                    borderaxespad=0.2)
    for txt in leg.get_texts():
        txt.set_color(t['ink'])
    fig.suptitle('Every submission, public vs private score', x=0.012, ha='left', color=t['ink'],
                 fontsize=12)
    fig.tight_layout()
    out = ROOT / f'docs/img/scores-{theme}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=t['surface'])
    print('wrote', out)


if __name__ == '__main__':
    for theme in THEMES:
        draw(theme)
    r31 = [r for r in ROWS if r['public'] and r['model'] == '31B']
    pub = [float(r['public']) for r in r31]
    prv = [float(r['private']) for r in r31]
    print(f'31B scored submissions: {len(r31)}; public-private correlation r = '
          f'{statistics.correlation(pub, prv):.2f}')
    k25 = [r for r in r31 if r['config'] == 'k25']
    print('k25 draws public', [r['public'] for r in k25], 'private', [r['private'] for r in k25])
