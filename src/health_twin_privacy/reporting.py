# SPDX-License-Identifier: MIT
"""Render the synthetic-only experiment plots."""
import numpy as np


def write_plots(out, clients, samples, report, ledger=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mode='private' if 'private' in samples else next(iter(samples))
    fig,axes=plt.subplots((len(clients)+1)//2,2,figsize=(12,2.6*((len(clients)+1)//2)),sharex=True,squeeze=False)
    for ax,ex in zip(axes.ravel(),samples[mode]):
        t=np.arange(1,len(ex['mean'])+1)*5/60
        ax.plot(t,ex['observed'],label='Observed',color='#233e54'); ax.plot(t,ex['mean'],label='Reconstructed',color='#ca672b')
        ax.fill_between(t,ex['lo'],ex['hi'],color='#ca672b',alpha=.18,label='90% parameter-sample interval')
        ax.set_title('Synthetic adult '+ex['client']); ax.set_ylabel('mg/dL'); ax.set_xlabel('Hours into segment')
    for ax in axes.ravel()[len(clients):]: ax.set_visible(False)
    handles,labels=axes.ravel()[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.967))
    fig.suptitle(f'{mode.title()}: first held-out segment per patient (reconstruction)',y=.99)
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(out/'trajectories.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for m,v in report['models'].items(): ax.plot(np.arange(1,len(v['train_objective'])+1),v['train_objective'],label=m)
    ax.set(xlabel='Round / epoch group',ylabel='Negative ELBO per segment',title='Training objective'); ax.legend(); fig.tight_layout(); fig.savefig(out/'training.png',dpi=150); plt.close(fig)

    if ledger is not None:
        fig,ax=plt.subplots(figsize=(7,4))
        rows=ledger['epsilon_by_round']; ax.plot([x['round'] for x in rows],[x['epsilon'] for x in rows],marker='o')
        ax.set(xlabel='Federated round',ylabel='Conditional epsilon',title='Declared model-release budget (same for each client)')
        ax.set_xticks([x['round'] for x in rows] if len(rows)<=12 else ax.get_xticks())
        ax.text(.02,.98,'Ideal Gaussian accounting, not attestation',transform=ax.transAxes,va='top',fontsize=9)
        fig.tight_layout(); fig.savefig(out/'privacy_budget.png',dpi=150); plt.close(fig)

