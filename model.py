from pathlib import Path # File and directory management
import numpy as np, pandas as pd # numpy: Numerical computing, arrays, matrices and linear algebra
# pandas: Reading and processing historical competition data
from scipy.optimize import minimize # Numerical optimization
from scipy.special import logsumexp # Specialized mathematical functions

HALF_LIFE=180   # Model Parameters
LAM=0.1         
TARGET=pd.Timestamp("2027-03-06") # Our Target Competition
FIELD=["Andrew Jacked","Nick Walker","Samson Dauda","Hadi Choopan","Brandon Curry","Mohamed Foda",
       "Akim Williams","Blessing Awodibu","Sasan Heirati","Patrick Moore","Leandro Sencini Peres","Eric Wood"]

HERE=Path(__file__).resolve().parent # Loading Historical Competition Results
data=pd.read_csv(HERE/"results.csv",parse_dates=["date"],dtype={"place":str})
NAMES=sorted(set(data.athlete)|set(FIELD)); IX={n:i for i,n in enumerate(NAMES)}
EVENTS=[]   # (name, date, athlete ids best first, how many are ranked rather than tied)
for (date,name),g in data.groupby(["date","event"],sort=True):
    EVENTS.append((name,date,np.array([IX[a] for a in g.athlete]),int((g.place!="tied").sum())))

def softmax(x): return np.exp(x-logsumexp(x))

def stages(events,asof): # The Stages Function
    """Break every contest into 'who wins among those left?' questions, with a time weight."""
    for _,date,ids,ranked in events:
        w=0.5**((asof-date).days/HALF_LIFE)
        for k in range(min(ranked,len(ids)-1)):
            yield w,ids[k:]

def loss(s,events,asof): # The Loss Function
    value=0.5*LAM*s@s; grad=LAM*s
    for w,rest in stages(events,asof):
        value+=w*(logsumexp(s[rest])-s[rest[0]])
        grad[rest]+=w*softmax(s[rest]); grad[rest[0]]-=w
    return value,grad

def fit(events,asof):
    return minimize(loss,np.zeros(len(NAMES)),args=(events,asof),jac=True,method="L-BFGS-B").x

def covariance(s,events,asof):
    H=LAM*np.eye(len(s))
    for w,rest in stages(events,asof):
        p=softmax(s[rest]); H[np.ix_(rest,rest)]+=w*(np.diag(p)-np.outer(p,p))
    return np.linalg.inv(H)

def backtest():
    """Predict each Arnold and Olympia since 2023 using earlier results only."""
    rows=[]
    for name,date,ids,ranked in EVENTS:
        if not name.startswith(("Arnold","Olympia")) or date.year<2023: continue
        p=softmax(fit([e for e in EVENTS if e[1]<date],date)[ids])
        rows.append(dict(event=name,winner=NAMES[ids[0]],pick=NAMES[ids[np.argmax(p)]],
            p_winner=p[0],log_loss=-np.log(p[0]),winner_in_top3=bool((p>p[0]).sum()<3)))
    return pd.DataFrame(rows)

def history(field):
    """Each athlete's rating right after every contest (empty before their first one)."""
    rows={}
    for i,(_,date,_,_) in enumerate(EVENTS):
        past=EVENTS[:i+1]; s=fit(past,date)
        seen=set(np.concatenate([e[2] for e in past]))
        rows[date]=[s[IX[a]] if IX[a] in seen else np.nan for a in field]
    return pd.DataFrame.from_dict(rows,orient="index",columns=field)

def forecast(field,n=200_000,seed=1): 
    s=fit(EVENTS,TARGET); ids=[IX[a] for a in field] 
    cov=covariance(s,EVENTS,TARGET)[np.ix_(ids,ids)]
    rng=np.random.default_rng(seed)
    x=rng.multivariate_normal(s[ids],cov,size=n)+rng.gumbel(size=(n,len(ids)))
    place=(-x).argsort(1).argsort(1)+1
    places=np.stack([(place==k).mean(0) for k in range(1,len(ids)+1)],axis=1)
    table=pd.DataFrame(dict(athlete=field,win=(place==1).mean(0),top3=(place<=3).mean(0),
        top5=(place<=5).mean(0),shows=[int(sum(i in e[2] for e in EVENTS)) for i in ids]
        )).sort_values("win",ascending=False)
    return table,places

if __name__=="__main__":
    bt=backtest()
    print(bt.round(3).to_string(index=False))
    print(f"\nwinner picked: {(bt.winner==bt['pick']).sum()}/{len(bt)}   "
          f"winner in top 3: {bt.winner_in_top3.sum()}/{len(bt)}   log loss: {bt.log_loss.mean():.3f}")
    result,places=forecast(FIELD)
    print("\n2027 forecast\n"+result.round(3).to_string(index=False))
    result.to_csv(HERE/"forecast_2027.csv",index=False)

    from charts import make_dashboard
    make_dashboard(result,places,FIELD,bt,history(FIELD),HERE/"dashboard_2027.png")
    print("\nSaved forecast_2027.csv and dashboard_2027.png")
