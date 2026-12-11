import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score,adjusted_rand_score,davies_bouldin_score
from scipy.spatial.distance import cdist
from itertools import combinations
from pathlib import Path
p=Path('/mnt/data'); df=pd.read_csv(p/'exercise_features(1).csv');df=df[(df.move.str.lower()!='pass')&(df.nearest_own_stone>0)&(df.nearest_opponent_stone>0)].copy().reset_index(drop=True)
f=list(df.columns[5:]); exp={'baseline':f,'no_utility':[x for x in f if x!='utility_gap'],'no_decision':[x for x in f if x not in f[4:7]],'sequence_only':f[:10],'positional_only':f[10:]}; X=StandardScaler().fit_transform(df[f]); side=20; N=10000
# Online rectangular SOM with PCA initialization and MiniSom-style decay.
def train(x,seed):
 r=np.random.RandomState(seed);r.rand(side,side,x.shape[1]);idx=np.arange(N)%len(x);r.shuffle(idx)
 _,v=np.linalg.eigh(np.cov(x,rowvar=False));t=np.linspace(-1,1,side);w=x.mean(0)+t[:,None,None]*v[:,-1]+t[None,:,None]*v[:,-2];a=np.arange(side)
 for i,j in enumerate(idx):
  delta=x[j]-w;u,z=np.unravel_index(np.argmin(np.linalg.norm(delta,axis=-1)),(side,side));dec=1+i/(N/2);sig=5/dec;g=np.outer(np.exp(-(a-u)**2/(2*sig*sig)),np.exp(-(a-z)**2/(2*sig*sig)))*(.5/dec);w+=g[:,:,None]*delta
 flat=w.reshape(-1,x.shape[1]); bmu=cdist(x,flat).argmin(1);return AgglomerativeClustering(n_clusters=3).fit_predict(flat)[bmu]
labels={};rows=[];profiles=[];seeds=[42,43,44,45,46];ix=np.random.RandomState(42).choice(len(X),1500,replace=False)
for seed in seeds:
 for name,cols in exp.items():
  x=StandardScaler().fit_transform(df[cols]);y=train(x,seed);labels[name,seed]=y;counts=np.bincount(y,minlength=3);means=df.groupby(y).winrateDrop.mean();sil=lambda a:silhouette_score(a[ix],y[ix]) if len(np.unique(y[ix]))>1 else np.nan
  rows.append(dict(experiment=name,seed=seed,silhouette=sil(x),silhouette_reference=sil(X),ari_baseline=adjusted_rand_score(labels['baseline',seed],y),min_cluster=int(counts.min()),winrate_mean_range=means.max()-means.min()))
  if seed==42:
   print(name,counts,means.round(3).to_dict(),flush=True)
   for c,g in df.groupby(y):profiles.append(dict(experiment=name,cluster=c,count=len(g),mean=g.winrateDrop.mean(),median=g.winrateDrop.median(),above_30pp=(g.winrateDrop>.3).mean(),**g[f].mean().to_dict()))
metrics=pd.DataFrame(rows);metrics.to_csv(p/'ablation_metrics.csv',index=False);pd.DataFrame(profiles).to_csv(p/'ablation_profiles.csv',index=False)
print(metrics.groupby('experiment')[['ari_baseline','silhouette_reference','winrate_mean_range','min_cluster']].agg(['mean','std']).round(3).to_string(),flush=True)
for name in exp:print('STABILITY',name,np.mean([adjusted_rand_score(labels[name,a],labels[name,b]) for a,b in combinations(seeds,2)]),flush=True)
for name in exp:df['ablation_'+name]=labels[name,42]
df.to_csv(p/'ablation_labels.csv',index=False)
