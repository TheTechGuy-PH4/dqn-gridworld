"""Build white-background MotherLand figures from verified saved evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from dqn_gridworld.publishing import verify_results

PURPLE='#4A206A';GOLD='#8C6B18';STEEL='#747B87';LIGHT='#E6E8EC'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    args=parser.parse_args();root=args.root.resolve();data=verify_results(root)
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':8,
        'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'legend.fontsize':7,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    outputs=(root/'docs/figures',root/'paper/figures')
    for path in outputs:path.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        for path in outputs:
            fig.savefig(path/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
            fig.savefig(path/(name+'.svg'),bbox_inches='tight',facecolor='white')
            fig.savefig(path/(name+'.pdf'),bbox_inches='tight',facecolor='white')
        plt.close(fig)
    rows={(r['family'],r['seed']):r for r in data['rows']};seeds=[7,21,42,84,2026]
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.65))
    markers=['o','s','^','v','P']
    for ax,key,label in zip(axes,('goal_arrival_rate','mean_steps_successful_episodes'),
                           ('Goal arrivals (%)','Attempted moves on successful episodes')):
        factor=100 if key.endswith('_rate') else 1
        for offset,seed in zip(np.linspace(-.1,.1,5),seeds):
            ax.plot([offset,1+offset],[rows[(f,seed)]['sampled_final']['summary'][key]*factor for f in ('dqn','tabular')],
                    color=LIGHT,linewidth=.8,zorder=1)
        for x,(family,color) in enumerate((('dqn',PURPLE),('tabular',GOLD))):
            values=[rows[(family,s)]['sampled_final']['summary'][key]*factor for s in seeds]
            for offset,value,marker in zip(np.linspace(-.1,.1,5),values,markers):
                ax.scatter(x+offset,value,color=color,marker=marker,s=22,zorder=3)
            stat=data['sampled'][family][key]
            ax.errorbar(x,stat['mean']*factor,yerr=stat['sample_sd']*factor,
                        color='black',fmt='D',markersize=3,capsize=4,zorder=4)
        ax.set_xticks([0,1],['DQN','Tabular Q-learning']);ax.set_xlim(-.35,1.5)
        ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylim(95,100);axes[0].set_title('Reserved scenarios: goal arrivals')
    axes[1].set_ylim(6.1,6.9);axes[1].set_title('Successful-route effort')
    fig.tight_layout(pad=.6,rect=(0,.10,1,1))
    fig.legend(handles=[Line2D([0],[0],color='black',marker=m,linestyle='',label=f'Seed {s}',markersize=4) for s,m in zip(seeds,markers)],loc='lower center',ncol=5,fontsize=6)
    save(fig,'final-navigation-outcomes')

    fig,axes=plt.subplots(2,1,figsize=(6.6,3.7),sharex=True)
    for family,color in (('dqn',PURPLE),('tabular',GOLD)):
        histories=[]
        for seed in seeds:
            history=json.loads((root/rows[(family,seed)]['run_path']/'monitoring-evaluations.json').read_text())
            x=np.array([h['training_step'] for h in history])/1000
            y=np.array([[h['evaluation']['summary']['goal_arrival_rate']*100,
                         h['evaluation']['summary']['mean_episode_return']] for h in history])
            histories.append(y)
            for j,ax in enumerate(axes):ax.plot(x,y[:,j],color=color,alpha=.22,linewidth=.7)
        mean=np.mean(histories,axis=0)
        for j,ax in enumerate(axes):ax.plot(x,mean[:,j],color=color,linewidth=1.7,label='DQN' if family=='dqn' else 'Tabular Q-learning')
    axes[0].set_ylabel('Monitoring goal arrivals (%)');axes[0].set_ylim(0,103)
    axes[1].set_ylabel('Monitoring collected reward');axes[1].set_xlabel('Training transitions (thousands)')
    axes[0].legend(loc='lower right',ncol=2)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout(pad=.6);save(fig,'monitoring-learning-curves')

    signatures=[]
    for row in data['rows']:
        signature=tuple(row['actions'])
        if signature not in signatures:signatures.append(signature)
    # Cover every unique selected policy; no seed is chosen by final score.
    reference=tuple(json.loads((root/data['plan']['prior_evidence']['model_reference']/'planned-policy.json').read_text())['greedy_actions'])
    fig,axes=plt.subplots(2,2,figsize=(6.6,4.3))
    vectors=[(0,-1),(1,0),(0,1),(-1,0)]
    titles=['A: Planning / DQN seed 7','B: Tabular seed 7',
            'C: DQN seeds 21, 84, 2026','D: DQN 42 / Tabular 21, 42, 84, 2026']
    for ax,signature,title in zip(axes.flat,signatures,titles):
        for row in range(3):
            for col in range(4):
                pos=(row,col)
                fill='#FFFFFF'
                if pos==(1,1):fill='#190B2D'
                elif pos==(0,3):fill='#F8F0D5'
                elif pos==(1,3):fill='#EFE6F5'
                ax.add_patch(Rectangle((col,row),1,1,facecolor=fill,edgecolor=STEEL,linewidth=.65))
                if pos==(1,1):continue
                ax.text(col+.07,row+.93,f'({row},{col})',fontsize=5.5,color=STEEL)
                if pos in ((0,3),(1,3)):
                    ax.text(col+.5,row+.48,'+1 goal' if row==0 else '-1 terminal',ha='center',va='center',fontsize=7,color=PURPLE)
                else:
                    idx=data['rows'][0]['states'].index([row,col]);action=signature[idx]
                    dx,dy=vectors[action];color=PURPLE if action==reference[idx] else GOLD
                    ax.annotate('',xy=(col+.5+dx*.22,row+.46+dy*.22),xytext=(col+.5-dx*.17,row+.46-dy*.17),
                                arrowprops={'arrowstyle':'-|>','color':color,'lw':1.35,'mutation_scale':11})
                    if pos==(2,0):ax.text(col+.08,row+.20,'S',fontsize=7,fontweight='bold',color=PURPLE)
        ax.set_xlim(0,4);ax.set_ylim(3,0);ax.set_aspect('equal');ax.axis('off');ax.set_title(title,fontsize=7.5,pad=4)
    fig.tight_layout(pad=.65,h_pad=1.1);save(fig,'selected-policy-groups')
    print('Built three PNG/SVG/PDF figure sets in docs/figures and paper/figures.')


if __name__=='__main__':main()
