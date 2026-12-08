
# Bolt-GAN Energy Appliances experiment
# LSTM generator/discriminator; KL-driven feedback; TimeGAN and CGAN baselines.
# CTGAN is included as an optional tabular baseline and runs when `ctgan` is installed.

import os, json, random, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance, entropy
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
SEQ_LEN = 24
STRIDE = 12
EPOCHS = 5                 # increase for final production runs
BATCH_SIZE = 64
HIDDEN = 32
LATENT = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "BoltGAN_EnergyAppliances_Results"
os.makedirs(OUT, exist_ok=True)

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
seed_all()

# ---------- Load and chronological split ----------
df = pd.read_csv("KAG_energydata_complete.csv")
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
dates = df["date"].copy() if "date" in df.columns else None
numeric = df.drop(columns=["date"], errors="ignore").select_dtypes(include=[np.number]).copy()
numeric = numeric.replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").ffill().bfill()
cols = numeric.columns.tolist()
target_idx = cols.index("Appliances")
split_row = int(len(numeric) * 0.80)
scaler = StandardScaler().fit(numeric.iloc[:split_row])
scaled = scaler.transform(numeric).astype("float32")
train_rows, test_rows = scaled[:split_row], scaled[split_row:]

def make_windows(a, seq=SEQ_LEN, stride=STRIDE):
    if len(a) < seq: raise ValueError("Not enough rows to form sequence windows.")
    return np.stack([a[i:i+seq] for i in range(0, len(a)-seq+1, stride)])
train_np, test_np = make_windows(train_rows), make_windows(test_rows)
X_train = torch.tensor(train_np, dtype=torch.float32)
train_loader = DataLoader(TensorDataset(X_train), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
n_features = train_np.shape[-1]

# ---------- Shared LSTM GAN modules ----------
class LSTMGenerator(nn.Module):
    def __init__(self, zdim=LATENT, hidden=HIDDEN, outdim=n_features):
        super().__init__()
        self.lstm = nn.LSTM(zdim, hidden, batch_first=True, num_layers=2)
        self.proj = nn.Linear(hidden, outdim)
    def forward(self, z): return self.proj(self.lstm(z)[0])

class LSTMDiscriminator(nn.Module):
    def __init__(self, indim=n_features, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(indim, hidden, batch_first=True, num_layers=2, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden*2, hidden), nn.LeakyReLU(.2), nn.Linear(hidden, 1))
    def forward(self, x): return self.head(self.lstm(x)[0].mean(dim=1))

def noise(b, t=SEQ_LEN, zdim=LATENT): return torch.randn(b,t,zdim,device=DEVICE)

def hist_kl(real, fake, bins=40):
    # Average marginal KL(real || fake), using common fixed bins and smoothing.
    vals=[]
    r=real.detach().cpu().numpy().reshape(-1, real.shape[-1])
    f=fake.detach().cpu().numpy().reshape(-1, fake.shape[-1])
    for j in range(r.shape[1]):
        lo=min(r[:,j].min(), f[:,j].min()); hi=max(r[:,j].max(), f[:,j].max())
        if hi-lo < 1e-8: continue
        edges=np.linspace(lo,hi,bins+1)
        pr,_=np.histogram(r[:,j],edges,density=False)
        pf,_=np.histogram(f[:,j],edges,density=False)
        pr=(pr+1e-6)/(pr.sum()+bins*1e-6); pf=(pf+1e-6)/(pf.sum()+bins*1e-6)
        vals.append(entropy(pr,pf))
    return float(np.mean(vals)) if vals else 0.0

# ---------- Bolt-GAN: LSTM + KL feedback loop ----------
def train_boltgan():
    G=LSTMGenerator().to(DEVICE); D=LSTMDiscriminator().to(DEVICE)
    go=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(.5,.9))
    do=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(.5,.9))
    bce=nn.BCEWithLogitsLoss()
    feedback_gain=1.0; history=[]; feedback=[]
    for ep in range(EPOCHS):
        gl=[]; dl=[]
        for (real,) in train_loader:
            real=real.to(DEVICE); b=len(real)
            z=noise(b)*feedback_gain
            fake=G(z)
            do.zero_grad()
            lossD=bce(D(real),torch.ones(b,1,device=DEVICE))+bce(D(fake.detach()),torch.zeros(b,1,device=DEVICE))
            lossD.backward(); do.step()
            go.zero_grad()
            fake=G(z)
            lossG=bce(D(fake),torch.ones(b,1,device=DEVICE))
            lossG.backward(); go.step()
            gl.append(lossG.item()); dl.append(lossD.item())
        # KL feedback update at each epoch (five checkpoints = 20% intervals)
        with torch.no_grad():
            sample=G(noise(min(256,len(X_train)))*feedback_gain)
            real_sample=X_train[:len(sample)].to(DEVICE)
            kl=hist_kl(real_sample,sample)
            # Stable bounded controller: high KL increases latent exploration.
            feedback_gain=float(np.clip(feedback_gain*np.exp(0.05*np.tanh(kl-0.5)),0.5,2.0))
        history.append({"epoch":ep+1,"generator_loss":np.mean(gl),"discriminator_loss":np.mean(dl)})
        feedback.append({"epoch":ep+1,"KL_real_fake":kl,"latent_feedback_gain":feedback_gain})
        print(f"Bolt-GAN epoch {ep+1}/{EPOCHS}: KL={kl:.4f}, gain={feedback_gain:.3f}")
    return G, pd.DataFrame(history), pd.DataFrame(feedback), feedback_gain

# ---------- CGAN: LSTM generator conditioned on appliance-use class ----------
class ConditionalGenerator(nn.Module):
    def __init__(self, ncond=4):
        super().__init__()
        self.lstm=nn.LSTM(LATENT+ncond,HIDDEN,batch_first=True,num_layers=2)
        self.proj=nn.Linear(HIDDEN,n_features)
    def forward(self,z,c):
        cc=c[:,None,:].expand(-1,z.shape[1],-1)
        return self.proj(self.lstm(torch.cat([z,cc],dim=-1))[0])
class ConditionalDiscriminator(nn.Module):
    def __init__(self,ncond=4):
        super().__init__()
        self.lstm=nn.LSTM(n_features+ncond,HIDDEN,batch_first=True,num_layers=2,bidirectional=True)
        self.head=nn.Linear(HIDDEN*2,1)
    def forward(self,x,c):
        cc=c[:,None,:].expand(-1,x.shape[1],-1)
        return self.head(self.lstm(torch.cat([x,cc],dim=-1))[0].mean(1))
def train_cgan():
    # Condition bins are fitted only on training Appliance values.
    vals=train_np[:,:,-1] if False else train_np[:,:,target_idx].mean(axis=1)
    edges=np.quantile(vals,[0,.25,.5,.75,1]); edges=np.unique(edges)
    if len(edges)<3: edges=np.linspace(vals.min()-1e-4,vals.max()+1e-4,5)
    cond_ids=np.clip(np.digitize(vals,edges[1:-1]),0,3)
    conds=np.eye(4,dtype="float32")[cond_ids]
    ds=DataLoader(TensorDataset(X_train,torch.tensor(conds)),batch_size=BATCH_SIZE,shuffle=True,drop_last=True)
    G=ConditionalGenerator().to(DEVICE); D=ConditionalDiscriminator().to(DEVICE)
    go=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(.5,.9)); do=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(.5,.9))
    bce=nn.BCEWithLogitsLoss(); hist=[]
    for ep in range(EPOCHS):
        gl=[];dl=[]
        for real,c in ds:
            real=real.to(DEVICE); c=c.to(DEVICE); b=len(real); z=noise(b)
            fake=G(z,c)
            do.zero_grad()
            ld=bce(D(real,c),torch.ones(b,1,device=DEVICE))+bce(D(fake.detach(),c),torch.zeros(b,1,device=DEVICE))
            ld.backward();do.step()
            go.zero_grad(); lg=bce(D(G(z,c),c),torch.ones(b,1,device=DEVICE));lg.backward();go.step()
            gl.append(lg.item());dl.append(ld.item())
        hist.append({"epoch":ep+1,"generator_loss":np.mean(gl),"discriminator_loss":np.mean(dl)})
        print(f"CGAN epoch {ep+1}/{EPOCHS}")
    return G,pd.DataFrame(hist),edges
def sample_cgan(G,n,edges):
    # Sample conditions from empirical training proportions.
    vals=train_np[:,:,target_idx].mean(axis=1)
    ids=np.clip(np.digitize(vals,edges[1:-1]),0,3)
    probs=np.bincount(ids,minlength=4).astype(float); probs/=probs.sum()
    cids=np.random.choice(4,n,p=probs); c=torch.tensor(np.eye(4,dtype="float32")[cids],device=DEVICE)
    with torch.no_grad(): return G(noise(n),c).cpu().numpy()

# ---------- Compact TimeGAN-style baseline ----------
# Embedder/recovery, supervisor, generator and discriminator; trained in staged phases.
class TimeGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.LSTM(n_features,HIDDEN,batch_first=True)
        self.embed_out=nn.Linear(HIDDEN,LATENT)
        self.recover=nn.LSTM(LATENT,HIDDEN,batch_first=True)
        self.recover_out=nn.Linear(HIDDEN,n_features)
        self.generator=nn.LSTM(LATENT,HIDDEN,batch_first=True)
        self.gen_out=nn.Linear(HIDDEN,LATENT)
        self.supervisor=nn.LSTM(LATENT,HIDDEN,batch_first=True)
        self.sup_out=nn.Linear(HIDDEN,LATENT)
        self.disc=nn.LSTM(LATENT,HIDDEN,batch_first=True,bidirectional=True)
        self.disc_out=nn.Linear(HIDDEN*2,1)
    def H(self,x): return self.embed_out(self.embed(x)[0])
    def X(self,h): return self.recover_out(self.recover(h)[0])
    def S(self,h): return self.sup_out(self.supervisor(h)[0])
    def G(self,z): return self.gen_out(self.generator(z)[0])
    def D(self,h): return self.disc_out(self.disc(h)[0].mean(1))
def train_timegan():
    m=TimeGAN().to(DEVICE)
    opt_e=torch.optim.Adam(list(m.embed.parameters())+list(m.embed_out.parameters())+list(m.recover.parameters())+list(m.recover_out.parameters()),lr=1e-3)
    mse=nn.MSELoss()
    # Phase 1: reconstruction pretraining
    for ep in range(EPOCHS):
        for (x,) in train_loader:
            x=x.to(DEVICE); opt_e.zero_grad(); h=m.H(x); xr=m.X(h); loss=mse(xr,x);loss.backward();opt_e.step()
    # Phase 2: supervised latent dynamics
    opt_s=torch.optim.Adam(list(m.supervisor.parameters())+list(m.sup_out.parameters()),lr=1e-3)
    for ep in range(EPOCHS):
        for (x,) in train_loader:
            x=x.to(DEVICE); h=m.H(x).detach(); opt_s.zero_grad()
            loss=mse(m.S(h)[:,:-1],h[:,1:]);loss.backward();opt_s.step()
    # Phase 3: adversarial training in latent space
    opt_g=torch.optim.Adam(list(m.generator.parameters())+list(m.gen_out.parameters())+list(m.supervisor.parameters())+list(m.sup_out.parameters()),lr=2e-4)
    opt_d=torch.optim.Adam(list(m.disc.parameters())+list(m.disc_out.parameters()),lr=2e-4)
    bce=nn.BCEWithLogitsLoss(); history=[]
    for ep in range(EPOCHS):
        gl=[];dl=[]
        for (x,) in train_loader:
            x=x.to(DEVICE); b=len(x); h=m.H(x).detach()
            z=noise(b)
            opt_g.zero_grad()
            ehat=m.G(z); shat=m.S(ehat)
            adv=bce(m.D(shat),torch.ones(b,1,device=DEVICE))
            sup=mse(shat[:,:-1],shat[:,1:].detach())
            rec=mse(m.X(shat),x)
            lg=adv+10*sup+rec
            lg.backward();opt_g.step()
            opt_d.zero_grad()
            ld=bce(m.D(h),torch.ones(b,1,device=DEVICE))+bce(m.D(shat.detach()),torch.zeros(b,1,device=DEVICE))
            ld.backward();opt_d.step()
            gl.append(lg.item());dl.append(ld.item())
        history.append({"epoch":ep+1,"generator_loss":np.mean(gl),"discriminator_loss":np.mean(dl)})
        print(f"TimeGAN epoch {ep+1}/{EPOCHS}")
    return m,pd.DataFrame(history)
def sample_timegan(m,n):
    with torch.no_grad(): return m.X(m.S(m.G(noise(n)))).cpu().numpy()

# ---------- Metrics and plots ----------
def inverse(a): return scaler.inverse_transform(a.reshape(-1,n_features)).reshape(a.shape)
def distribution_metrics(real, fake, method):
    r=inverse(real).reshape(-1,n_features); f=inverse(fake).reshape(-1,n_features)
    rows=[]
    for j,c in enumerate(cols):
        lo=min(r[:,j].min(),f[:,j].min()); hi=max(r[:,j].max(),f[:,j].max())
        edges=np.linspace(lo,hi,51) if hi>lo else np.linspace(lo-1,hi+1,51)
        pr,_=np.histogram(r[:,j],edges); pf,_=np.histogram(f[:,j],edges)
        pr=(pr+1e-6)/(pr.sum()+50e-6); pf=(pf+1e-6)/(pf.sum()+50e-6)
        rows.append({"method":method,"variable":c,"real_mean":r[:,j].mean(),"synthetic_mean":f[:,j].mean(),
                     "mean_abs_diff":abs(r[:,j].mean()-f[:,j].mean()),
                     "real_std":r[:,j].std(),"synthetic_std":f[:,j].std(),
                     "wasserstein":wasserstein_distance(r[:,j],f[:,j]),
                     "JS_divergence":0.5*entropy(pr,0.5*(pr+pf))+0.5*entropy(pf,0.5*(pr+pf))})
    return rows
def tstr(real_train, real_test, synth, method):
    # Sequence-to-one forecast: past 23 multivariate observations -> next Appliances.
    def xy(a):
        xx=a[:,:-1,:].reshape(len(a),-1)
        yy=a[:,-1,target_idx]
        return xx,yy
    sx,sy=xy(synth); tx,ty=xy(real_test)
    # Scale y is standardized; invert before reporting.
    model=RandomForestRegressor(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=-1)
    model.fit(sx,sy); pred=model.predict(tx)
    ytrue=ty*scaler.scale_[target_idx]+scaler.mean_[target_idx]
    ypred=pred*scaler.scale_[target_idx]+scaler.mean_[target_idx]
    return {"method":method,"MAE":mean_absolute_error(ytrue,ypred),
            "RMSE":mean_squared_error(ytrue,ypred)**0.5,"R2":r2_score(ytrue,ypred)}
def save_plot(df, x, y, title, path):
    plt.figure(figsize=(8,4)); plt.plot(df[x],df[y],marker="o");plt.title(title);plt.xlabel(x);plt.ylabel(y);plt.tight_layout();plt.savefig(path,dpi=160);plt.close()

print("Dataset:",df.shape,"| train windows:",len(train_np),"| test windows:",len(test_np),"| device:",DEVICE)
# Baseline real-data model for reference
bolt, bolt_hist, feedback_hist, bolt_gain = train_boltgan()
cgan, cgan_hist, cgan_edges = train_cgan()
timegan, timegan_hist = train_timegan()

n_gen=len(test_np)
with torch.no_grad(): bolt_syn=bolt(noise(n_gen)*bolt_gain).cpu().numpy()
cgan_syn=sample_cgan(cgan,n_gen,cgan_edges)
timegan_syn=sample_timegan(timegan,n_gen)

synthetics={"Bolt-GAN":bolt_syn,"CGAN":cgan_syn,"TimeGAN":timegan_syn}
metric_rows=[]; tstr_rows=[]
for name,syn in synthetics.items():
    metric_rows += distribution_metrics(test_np,syn,name)
    tstr_rows.append(tstr(train_np,test_np,syn,name))
# Real-data upper reference
tstr_rows.append(tstr(train_np,test_np,train_np,"Real train reference"))

# Optional official CTGAN tabular baseline. It is not a sequential generator.
if __import__("importlib").util.find_spec("ctgan") is not None:
    from ctgan import CTGAN
    ct=CTGAN(epochs=EPOCHS,verbose=True)
    train_df=pd.DataFrame(inverse(train_rows),columns=cols)
    ct.fit(train_df)
    ct_rows=ct.sample(len(test_rows))
    ct_scaled=scaler.transform(ct_rows[cols]).astype("float32")
    # Compare row-wise marginals. For a sequence metric, no temporal claim is made.
    ct_windows=make_windows(ct_scaled,SEQ_LEN,STRIDE)
    metric_rows += distribution_metrics(test_np,ct_windows[:n_gen], "CTGAN (tabular; shuffled rows)")
    # Tabular TSTR: current-row covariates -> Appliance target.
    feats=[c for c in cols if c!="Appliances"]
    rr=pd.DataFrame(inverse(test_rows),columns=cols)
    tr=pd.DataFrame(inverse(train_rows),columns=cols)
    ctmodel=RandomForestRegressor(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=-1)
    ctmodel.fit(ct_rows[feats],ct_rows["Appliances"])
    pp=ctmodel.predict(rr[feats])
    tstr_rows.append({"method":"CTGAN (tabular row prediction)","MAE":mean_absolute_error(rr["Appliances"],pp),
                      "RMSE":mean_squared_error(rr["Appliances"],pp)**0.5,"R2":r2_score(rr["Appliances"],pp)})
else:
    print("CTGAN not run: install with `pip install ctgan` and rerun to include the official CTGAN baseline.")

pd.DataFrame(metric_rows).to_csv(os.path.join(OUT,"distribution_metrics.csv"),index=False)
tstr_df=pd.DataFrame(tstr_rows);tstr_df.to_csv(os.path.join(OUT,"TSTR_metrics.csv"),index=False)
bolt_hist.to_csv(os.path.join(OUT,"BoltGAN_training_history.csv"),index=False)
feedback_hist.to_csv(os.path.join(OUT,"BoltGAN_KL_feedback.csv"),index=False)
cgan_hist.to_csv(os.path.join(OUT,"CGAN_training_history.csv"),index=False)
timegan_hist.to_csv(os.path.join(OUT,"TimeGAN_training_history.csv"),index=False)
for name,syn in synthetics.items():
    pd.DataFrame(inverse(syn).reshape(-1,n_features),columns=cols).to_csv(os.path.join(OUT,name.replace("-","")+"_synthetic_rows.csv"),index=False)
save_plot(bolt_hist,"epoch","generator_loss","Bolt-GAN generator loss",os.path.join(OUT,"BoltGAN_generator_loss.png"))
save_plot(bolt_hist,"epoch","discriminator_loss","Bolt-GAN discriminator loss",os.path.join(OUT,"BoltGAN_discriminator_loss.png"))
save_plot(feedback_hist,"epoch","KL_real_fake","Bolt-GAN KL feedback",os.path.join(OUT,"BoltGAN_KL_feedback.png"))
save_plot(cgan_hist,"epoch","generator_loss","CGAN generator loss",os.path.join(OUT,"CGAN_generator_loss.png"))
save_plot(timegan_hist,"epoch","generator_loss","TimeGAN generator loss",os.path.join(OUT,"TimeGAN_generator_loss.png"))
# Distribution comparison for target variable
target_metrics=pd.DataFrame(metric_rows)
target_metrics=target_metrics[target_metrics.variable=="Appliances"]
plt.figure(figsize=(8,4))
plt.bar(target_metrics.method,target_metrics.wasserstein);plt.xticks(rotation=20,ha="right")
plt.ylabel("Wasserstein distance");plt.title("Appliances target distribution distance");plt.tight_layout()
plt.savefig(os.path.join(OUT,"Appliances_Wasserstein_comparison.png"),dpi=160);plt.close()
plt.figure(figsize=(8,4))
plt.bar(tstr_df.method,tstr_df.RMSE);plt.xticks(rotation=20,ha="right")
plt.ylabel("RMSE");plt.title("TSTR forecast RMSE (lower is better)");plt.tight_layout()
plt.savefig(os.path.join(OUT,"TSTR_RMSE_comparison.png"),dpi=160);plt.close()

summary={"dataset_rows":int(len(df)),"numeric_features":n_features,"train_windows":int(len(train_np)),
         "test_windows":int(len(test_np)),"sequence_length":SEQ_LEN,"stride":STRIDE,
         "epochs_per_model":EPOCHS,"device":DEVICE,"ctgan_available":bool(__import__("importlib").util.find_spec("ctgan") is not None),
         "boltgan_final_feedback_gain":float(bolt_gain),
         "note":"Pilot run with 5 epochs. CTGAN is optional and is not included when its package is unavailable. TimeGAN implementation is a compact PyTorch TimeGAN-style baseline, not the authors' official implementation."}
with open(os.path.join(OUT,"run_summary.json"),"w") as f: json.dump(summary,f,indent=2)
print("\nTSTR metrics:")
print(tstr_df.to_string(index=False))
print("\nTarget distribution metrics:")
print(target_metrics[["method","wasserstein","JS_divergence","mean_abs_diff"]].to_string(index=False))
print("\nSaved outputs to",OUT)
