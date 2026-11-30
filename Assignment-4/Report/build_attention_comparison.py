from pathlib import Path
import csv
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent/'evidence'
rows=list(csv.DictReader((p/'tables/task2a_grid.csv').open()))
fig, axes=plt.subplots(1,3,figsize=(8.5,2.55),layout='constrained')
for ax,(field,dtype,title) in zip(axes,[('forward ms','torch.float16','FP16 forward'),('peak allocated bytes','torch.float16','FP16 memory'),('peak allocated bytes','torch.float32','FP32 memory')]):
    for method in ('dense','tiled','sdpa'):
        subset=sorted((r for r in rows if r['method']==method and r['dtype']==dtype and r[field]),key=lambda r:int(r['tokens']))
        ax.plot([int(r['tokens']) for r in subset],[float(r[field])/(2**20 if 'bytes' in field else 1) for r in subset],marker='.',label=method.upper() if method=='sdpa' else method.capitalize())
    ax.set(xscale='log',yscale='log',xlabel='Tokens',ylabel='Memory (MiB)' if 'bytes' in field else 'Time (ms)',title=title)
    ax.set_xticks([256,1024,8192],['256','1,024','8,192'])
axes[0].legend(fontsize=8)
fig.savefig(p/'figures/task2a_time_memory.pdf')
lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r' & \multicolumn{3}{c}{Output error} & \multicolumn{3}{c}{Gradient error} \\',r'Tokens / dtype & Dense & Tiled & SDPA & Dense & Tiled & SDPA \\',r'\midrule']
for length in (256,512,1024):
    for dtype in ('float16','float32'):
        chosen=[next(r for r in rows if r['tokens']==str(length) and r['dtype']=='torch.'+dtype and r['method']==m) for m in ('dense','tiled','sdpa')]
        values=[format(float(r[field]),'.2g') for field in ('output max error','gradient max error') for r in chosen]
        lines.append(' & '.join([str(length)+' / '+dtype.replace('float','FP')]+values)+r' \\')
(p/'tables/task2a_errors.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n')

