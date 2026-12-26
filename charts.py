# The packages:
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")                      # save to file, no window needed
import matplotlib.pyplot as plt

def make_dashboard(result,places,field,backtest,history,path):
    """result, backtest: DataFrames. places[i,j] = chance athlete i of field finishes j+1.
    history: ratings over time, one column per athlete, indexed by date."""
    fig,ax=plt.subplots(2,2,figsize=(18,13),layout="constrained")
    fig.suptitle("2027 Arnold Classic Men’s Open: model forecast",fontsize=20,fontweight="bold")
    names=list(result.athlete); y=np.arange(len(names))

    a=ax[0,0]                              # 1. chances
    for col,label,colour in (("top5","Top 5","#cfd8e3"),("top3","Top 3","#7f9cc0"),("win","Win","#1f3b63")):
        a.barh(y,result[col]*100,color=colour,label=label)
    for i,v in enumerate(result.win): a.text(result.top5.iloc[i]*100+1,i,f"win {v:.0%}",va="center",fontsize=9)
    a.set(yticks=y,yticklabels=names,xlim=(0,100),xlabel="Probability (%)",title="Chance of winning, top 3, top 5")
    a.invert_yaxis(); a.legend(loc="lower right")

    a=ax[0,1]                              # 2. every finishing position
    grid=places[[field.index(n) for n in names]]*100
    im=a.imshow(grid,cmap="Blues",aspect="auto")
    for i in range(len(names)):
        for j in range(len(names)):
            if grid[i,j]>=5: a.text(j,i,f"{grid[i,j]:.0f}",ha="center",va="center",fontsize=8,
                                    color="white" if grid[i,j]>grid.max()*0.6 else "black")
    a.set(yticks=y,yticklabels=names,xticks=y,xticklabels=y+1,xlabel="Finishing place",title="Chance of each place (%)")
    fig.colorbar(im,ax=a,shrink=0.8)

    a=ax[1,0]                              # 3. rating history of the top 5
    for n in names[:5]: a.plot(history.index,history[n],marker="o",ms=4,label=n)
    a.set(title="Rating after each contest (top 5 contenders)",ylabel="Rating (higher is stronger)")
    a.axhline(0,color="grey",lw=0.8); a.legend(fontsize=9); a.tick_params(axis="x",rotation=30)

    a=ax[1,1]                              # 4. honesty check
    x=np.arange(len(backtest))
    a.bar(x,backtest.p_winner*100,color=np.where(backtest.winner==backtest["pick"],"#2e7d32","#b0bec5"))
    a.set_xticks(x,[f"{e}\n{w.split()[-1]}" for e,w in zip(backtest.event,backtest.winner)],rotation=45,ha="right",fontsize=9)
    a.set(ylabel="Probability given to the real winner (%)",title="Backtest (green = model picked the winner)")

    fig.savefig(path,dpi=130); plt.close(fig)
