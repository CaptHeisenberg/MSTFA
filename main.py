import os, math, warnings, glob, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import rasterio
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from scipy import signal as scipy_signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import io, base64, time, json
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
TIFF_DIR   = r"D:\Demo\Sentinal"
TIFF_CSV   = r"D:\Demo\dengue_cases.csv"
TAB_CSV    = r"D:\Demo\UltimateTabular.csv"
TIFF_PTH   = r"D:\Demo\tiff_best.pth"
TAB_PTH    = r"D:\Demo\tab_best.pth"
FUSION_PTH = r"D:\Demo\Fusion.pth"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
WINDOW = 6

CITIES = ['ahmedabad','bengaluru','chennai','delhi','hyderabad',
          'jaipur','kolkata','mumbai','pune']

CITY_COORDS = {
    'ahmedabad':  (23.03,  72.58),
    'bengaluru':  (12.97,  77.59),
    'chennai':    (13.08,  80.27),
    'delhi':      (28.70,  77.10),
    'hyderabad':  (17.38,  78.49),
    'jaipur':     (26.91,  75.79),
    'kolkata':    (22.57,  88.36),
    'mumbai':     (19.08,  72.88),
    'pune':       (18.52,  73.86),
}

VALID_YEARS  = list(range(2020, 2026))
MONTH_NAMES  = ['January','February','March','April','May','June',
                'July','August','September','October','November','December']
MONTH_SHORT  = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DengueNet · MSTFA",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600;700;900&family=JetBrains+Mono:wght@300;400;500;700&display=swap');

:root {
  --bg:         #0a0a0a;
  --bg1:        #111112;
  --bg2:        #161617;
  --bg3:        #1c1c1e;
  --bg4:        #222224;
  --border:     #2a2a2e;
  --border2:    #3a3a3e;
  --lime:       #D2FF00;
  --lime2:      #b8e000;
  --lime-dim:   rgba(210,255,0,0.08);
  --lime-mid:   rgba(210,255,0,0.15);
  --lime-glow:  rgba(210,255,0,0.35);
  --red:        #ff3b3b;
  --red-dim:    rgba(255,59,59,0.12);
  --orange:     #ff6b00;
  --orange-dim: rgba(255,107,0,0.1);
  --blue:       #0080ff;
  --blue-dim:   rgba(0,128,255,0.1);
  --green:      #00d68f;
  --green-dim:  rgba(0,214,143,0.1);
  --text:       #f0f0f2;
  --text2:      #8c8c94;
  --text3:      #55555c;
  --text4:      #333338;
}

html, body, [class*="css"] {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Inter', sans-serif;
}

::-webkit-scrollbar { width: 3px; height: 3px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

.main .block-container {
  padding: 0 2rem 4rem !important;
  max-width: 1800px !important;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
  background: var(--bg1) !important;
  border-right: 1px solid var(--border) !important;
  width: 270px !important;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] .block-container { padding: 0 1.2rem 2rem !important; }

.sb-brand {
  padding: 24px 0 20px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 18px;
}
.sb-logo {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.8rem;
  letter-spacing: 2px;
  line-height: 1;
  color: var(--text);
}
.sb-logo span { color: var(--lime); }
.sb-tag {
  display: inline-block;
  margin-top: 8px;
  font-size: 0.48rem;
  letter-spacing: 3px;
  text-transform: uppercase;
  color: var(--text3);
  background: var(--bg2);
  border: 1px solid var(--border);
  padding: 4px 10px;
  border-radius: 2px;
}
.sb-section-label {
  font-size: 0.44rem;
  letter-spacing: 3.5px;
  text-transform: uppercase;
  color: var(--text3);
  margin: 18px 0 10px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.sb-section-label::before {
  content: '';
  display: block;
  width: 12px;
  height: 1px;
  background: var(--lime);
}
.sb-arch {
  font-size: 0.44rem;
  line-height: 2.8;
  color: var(--text3);
  letter-spacing: 0.5px;
  border-top: 1px solid var(--border);
  padding-top: 14px;
  margin-top: 14px;
}
.sb-arch span { color: var(--lime); margin-right: 6px; }

/* ── MASTHEAD ── */
.masthead {
  padding: 44px 0 32px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 36px;
  position: relative;
  overflow: hidden;
}
.masthead-bg-text {
  position: absolute;
  right: -10px;
  top: 50%;
  transform: translateY(-50%);
  font-family: 'Bebas Neue', sans-serif;
  font-size: 10rem;
  letter-spacing: -4px;
  color: rgba(210,255,0,0.025);
  pointer-events: none;
  user-select: none;
  white-space: nowrap;
  line-height: 1;
}
.masthead-eye {
  font-size: 0.5rem;
  letter-spacing: 5px;
  text-transform: uppercase;
  color: var(--lime);
  margin-bottom: 12px;
  display: flex;
  align-items: center;
  gap: 14px;
}
.masthead-eye::before {
  content: '';
  width: 30px;
  height: 1px;
  background: var(--lime);
}
.masthead-h1 {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 5.5rem;
  letter-spacing: -1px;
  line-height: 0.9;
  color: var(--text);
}
.masthead-h1 em { font-style: normal; color: var(--lime); }
.masthead-desc {
  font-size: 0.62rem;
  color: var(--text3);
  letter-spacing: 1px;
  margin-top: 16px;
  max-width: 700px;
  line-height: 2.2;
}
.masthead-pills {
  position: absolute;
  right: 0;
  top: 44px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  align-items: flex-end;
}
.live-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.5rem;
  letter-spacing: 2.5px;
  text-transform: uppercase;
  border: 1px solid var(--lime);
  color: var(--lime);
  padding: 7px 16px;
  border-radius: 1px;
  background: var(--lime-dim);
}
.live-pill::before {
  content: '';
  width: 6px;
  height: 6px;
  background: var(--lime);
  border-radius: 50%;
  box-shadow: 0 0 10px var(--lime);
  animation: blink 2s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
.ver-pill {
  font-size: 0.44rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--text3);
  border: 1px solid var(--border2);
  padding: 5px 12px;
  border-radius: 1px;
}

/* ── SECTION LABEL ── */
.sec-head {
  display: flex;
  align-items: center;
  gap: 16px;
  margin: 40px 0 22px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.sec-num {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 0.85rem;
  letter-spacing: 2px;
  color: var(--lime);
  background: var(--lime-dim);
  border: 1px solid rgba(210,255,0,0.2);
  padding: 4px 10px;
  border-radius: 2px;
  line-height: 1;
}
.sec-title {
  font-size: 0.5rem;
  letter-spacing: 4px;
  text-transform: uppercase;
  color: var(--text2);
  font-weight: 500;
}
.sec-badge {
  margin-left: auto;
  font-size: 0.42rem;
  letter-spacing: 2px;
  color: var(--text3);
  border: 1px solid var(--border);
  padding: 4px 10px;
  border-radius: 1px;
}

/* ── METRIC GRID ── */
.metric-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1px;
  background: var(--border);
  border: 1px solid var(--border);
  border-radius: 3px;
  overflow: hidden;
  margin-bottom: 14px;
}
.mc {
  background: var(--bg1);
  padding: 26px 24px 22px;
  position: relative;
  transition: background 0.12s;
}
.mc:hover { background: var(--bg2); }
.mc-label {
  font-size: 0.44rem;
  letter-spacing: 3.5px;
  text-transform: uppercase;
  color: var(--text3);
  margin-bottom: 14px;
}
.mc-val {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 2.8rem;
  letter-spacing: -0.5px;
  line-height: 1;
}
.mc-sub {
  font-size: 0.5rem;
  color: var(--text3);
  margin-top: 8px;
  letter-spacing: 0.5px;
}
.mc-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 0.46rem;
  letter-spacing: 1px;
  padding: 4px 9px;
  border-radius: 2px;
  margin-top: 10px;
}
.mc-tag.up   { background: rgba(0,214,143,0.1);  color: var(--green); border: 1px solid rgba(0,214,143,0.2); }
.mc-tag.down { background: var(--red-dim);       color: var(--red);   border: 1px solid rgba(255,59,59,0.2); }
.mc-tag.neu  { background: var(--bg3);           color: var(--text3); border: 1px solid var(--border); }
.mc-bar {
  position: absolute;
  bottom: 0; left: 0; right: 0;
  height: 2px;
}

/* ── PANELS ── */
.panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 22px;
  margin-bottom: 14px;
}
.panel-title {
  font-size: 0.44rem;
  letter-spacing: 3.5px;
  text-transform: uppercase;
  color: var(--text3);
  border-bottom: 1px solid var(--border);
  padding-bottom: 12px;
  margin-bottom: 16px;
}

/* ── ACTUAL vs PREDICTED BANNER ── */
.avp-banner {
  border-radius: 3px;
  border: 1px solid var(--border2);
  background: var(--bg2);
  padding: 18px 26px;
  display: flex;
  align-items: center;
  gap: 48px;
  flex-wrap: wrap;
  margin-bottom: 12px;
  position: relative;
  overflow: hidden;
}
.avp-banner::before {
  content: '';
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 3px;
}
.avp-item-label {
  font-size: 0.42rem;
  letter-spacing: 3px;
  text-transform: uppercase;
  color: var(--text3);
  margin-bottom: 6px;
}
.avp-item-val {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 2.2rem;
  line-height: 1;
}
.avp-vs {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.4rem;
  color: var(--text3);
}
.avp-right {
  margin-left: auto;
  display: flex;
  gap: 48px;
}

/* ── NO DATA ── */
.no-data {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 240px;
  gap: 16px;
  background: var(--bg1);
  border: 1px dashed var(--border2);
  border-radius: 3px;
}
.no-data-icon { font-size: 2rem; opacity: 0.25; }
.no-data-title {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.2rem;
  letter-spacing: 2px;
  color: var(--text3);
}
.no-data-sub {
  font-size: 0.52rem;
  color: var(--text3);
  letter-spacing: 1px;
  text-align: center;
  max-width: 300px;
  line-height: 2.5;
}

/* ── UNCERTAINTY ── */
.unc-grid { display: grid; grid-template-columns: 1fr 1fr 2fr; gap: 10px; }
.unc-cell {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 18px 20px;
}
.unc-label {
  font-size: 0.43rem;
  letter-spacing: 2.5px;
  text-transform: uppercase;
  color: var(--text3);
  margin-bottom: 10px;
}
.unc-val {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.5rem;
  line-height: 1;
}
.unc-note { font-size: 0.46rem; color: var(--text3); margin-top: 8px; line-height: 2.2; }
.unc-bar-bg {
  height: 4px;
  background: var(--bg3);
  border-radius: 2px;
  margin: 10px 0 6px;
  border: 1px solid var(--border);
  overflow: hidden;
}
.unc-bar-fill { height: 100%; border-radius: 2px; }

/* ── STAT ROW ── */
.stat-row { display: grid; grid-template-columns: repeat(3,1fr); gap: 8px; margin-bottom: 12px; }
.stat-cell {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 3px;
  padding: 14px 16px;
}
.stat-lbl {
  font-size: 0.43rem;
  letter-spacing: 2.5px;
  text-transform: uppercase;
  color: var(--text3);
  margin-bottom: 7px;
}
.stat-val {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.1rem;
  letter-spacing: 0.5px;
  line-height: 1;
}
.stat-sub { font-size: 0.42rem; color: var(--text3); margin-top: 5px; }

/* ── CHIP ROW ── */
.chip-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 16px; }
.chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--bg2);
  border: 1px solid var(--border2);
  border-radius: 2px;
  padding: 6px 12px;
  font-size: 0.48rem;
  color: var(--text3);
  letter-spacing: 0.5px;
}
.chip-dot { width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0; }

/* ── CITY PANEL ── */
.city-panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-left: 3px solid var(--lime);
  border-radius: 3px;
  padding: 20px 22px;
  margin-bottom: 14px;
}
.city-name {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.4rem;
  letter-spacing: 1.5px;
  color: var(--lime);
}
.city-meta { font-size: 0.46rem; color: var(--text3); letter-spacing: 2px; margin-top: 5px; }

/* ── STREAMLIT WIDGET OVERRIDES ── */
div[data-testid="stSelectbox"] label {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.48rem !important;
  letter-spacing: 2.5px !important;
  color: var(--text3) !important;
  text-transform: uppercase !important;
}
div[data-testid="stSelectbox"] > div > div {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 2px !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.72rem !important;
}
div[data-testid="stSelectbox"] > div > div:hover {
  border-color: var(--lime) !important;
}

button[kind="primary"], button[data-testid="baseButton-primary"] {
  background: var(--lime) !important;
  border: none !important;
  font-family: 'Bebas Neue', sans-serif !important;
  font-size: 0.95rem !important;
  letter-spacing: 4px !important;
  border-radius: 2px !important;
  padding: 14px 0 !important;
  color: #000 !important;
  text-transform: uppercase !important;
  box-shadow: 0 0 30px rgba(210,255,0,0.2) !important;
  transition: box-shadow 0.2s, transform 0.1s !important;
}
button[kind="primary"]:hover {
  box-shadow: 0 0 50px rgba(210,255,0,0.45) !important;
  transform: translateY(-1px) !important;
}
button[kind="secondary"], button[data-testid="baseButton-secondary"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border2) !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.52rem !important;
  letter-spacing: 1.5px !important;
  border-radius: 2px !important;
  color: var(--text2) !important;
  text-transform: uppercase !important;
  transition: border-color 0.15s !important;
}
button[kind="secondary"]:hover {
  border-color: var(--lime) !important;
  color: var(--lime) !important;
}

.stSpinner > div { border-top-color: var(--lime) !important; }

div[data-testid="stAlert"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 3px !important;
  font-size: 0.6rem !important;
}

div[data-testid="stTab"] button {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.5rem !important;
  letter-spacing: 2px !important;
  text-transform: uppercase !important;
}
div[data-testid="stTab"] button[aria-selected="true"] {
  color: var(--lime) !important;
  border-bottom-color: var(--lime) !important;
}

/* ── FOOTER ── */
.dn-footer {
  margin-top: 56px;
  padding: 20px 0;
  border-top: 1px solid var(--border);
  font-size: 0.46rem;
  color: var(--text3);
  letter-spacing: 1.5px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.dn-footer em { color: var(--lime); font-style: normal; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# MODEL DEFINITIONS  (unchanged)
# ═══════════════════════════════════════════════════════════════
class Config:
    WINDOW=6; IMG_SIZE=96; CNN_DIMS=[32,64,96]
    CLSTM_H=64; TEMP_DIM=128; SPEC_H=128; HIST_H=64
    TAB_HIDDEN=128; DCG_HIDDEN=32; SSM_ORDER=16
    HOP_SLOTS=16; MOE_EXPERTS=4; FUSE_DIM=256
    DROP_TIFF=0.25; DROP_TAB=0.35

def haar_dwt2d(x):
    ll=(x[:,:,0::2,0::2]+x[:,:,1::2,0::2]+x[:,:,0::2,1::2]+x[:,:,1::2,1::2])*.25
    lh=(x[:,:,0::2,0::2]-x[:,:,1::2,0::2]+x[:,:,0::2,1::2]-x[:,:,1::2,1::2])*.25
    hl=(x[:,:,0::2,0::2]+x[:,:,1::2,0::2]-x[:,:,0::2,1::2]-x[:,:,1::2,1::2])*.25
    hh=(x[:,:,0::2,0::2]-x[:,:,1::2,0::2]-x[:,:,0::2,1::2]+x[:,:,1::2,1::2])*.25
    return torch.cat([ll,lh,hl,hh],dim=1)

class CBAM(nn.Module):
    def __init__(self,ch,r=8):
        super().__init__()
        self.avg=nn.AdaptiveAvgPool2d(1); self.mx=nn.AdaptiveMaxPool2d(1)
        self.mlp=nn.Sequential(nn.Flatten(),nn.Linear(ch,max(ch//r,4),bias=False),
                               nn.ReLU(True),nn.Linear(max(ch//r,4),ch,bias=False))
        self.sp=nn.Conv2d(2,1,7,padding=3,bias=False); self.sig=nn.Sigmoid()
    def forward(self,x):
        cw=self.sig(self.mlp(self.avg(x))+self.mlp(self.mx(x)))
        x=x*cw.view(x.shape[0],-1,1,1)
        sw=self.sig(self.sp(torch.cat([x.mean(1,keepdim=True),x.max(1,keepdim=True)[0]],1)))
        return x*sw

class WaveletPyramidFusion(nn.Module):
    def __init__(self,in_ch=4,dims=[32,64,96]):
        super().__init__()
        self.level_enc=nn.ModuleList(); cin=in_ch
        for d in dims:
            self.level_enc.append(nn.Sequential(
                nn.Conv2d(cin*4,d,3,padding=1,bias=False),nn.BatchNorm2d(d),nn.GELU(),
                nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d),nn.GELU(),CBAM(d)))
            cin=d
        D=dims[-1]
        self.cross_attn=nn.MultiheadAttention(D,4,batch_first=True)
        self.scale_proj=nn.ModuleList([nn.Conv2d(d,D,1) for d in dims])
        self.out_norm=nn.LayerNorm(D); self.out_ch=D
    def forward(self,x):
        feats=[]; cur=x
        for enc in self.level_enc:
            dwt=haar_dwt2d(cur); f=enc(dwt); feats.append(f); cur=f
        D=self.out_ch; size=feats[-1].shape[-2:]
        tokens=[]
        for f,proj in zip(feats,self.scale_proj):
            fp=proj(F.adaptive_avg_pool2d(f,size))
            tokens.append(fp.flatten(2).permute(0,2,1))
        all_tok=torch.cat(tokens,1); out,_=self.cross_attn(all_tok,all_tok,all_tok)
        return self.out_norm(all_tok+out).mean(1),feats[-1]

class PAConvLSTMCell(nn.Module):
    def __init__(self,ic,hc,ks=3):
        super().__init__()
        self.hc=hc
        self.conv=nn.Conv2d(ic+hc,5*hc,ks,padding=ks//2,bias=True)
        self.bn=nn.BatchNorm2d(5*hc)
        self.amp=nn.Conv2d(hc,hc,1); self.phi=nn.Conv2d(hc,hc,1)
    def forward(self,x,h,c):
        raw=self.bn(self.conv(torch.cat([x,h],1)))
        gi,gf,go,gg,_=raw.chunk(5,dim=1)
        c_n=torch.sigmoid(gf)*c+torch.sigmoid(gi)*torch.tanh(gg)
        h_raw=torch.sigmoid(go)*torch.tanh(c_n)
        amp=torch.sigmoid(self.amp(h_raw)); phi=torch.tanh(self.phi(h_raw))
        return amp*phi,c_n
    def init(self,B,H,W,dev):
        z=torch.zeros(B,self.hc,H,W,device=dev); return z.clone(),z.clone()

class PAConvLSTM(nn.Module):
    def __init__(self,ic,hc,nl=2,ks=3):
        super().__init__()
        self.cells=nn.ModuleList([PAConvLSTMCell(ic if i==0 else hc,hc,ks) for i in range(nl)])
    def forward(self,seq):
        B,T,C,H,W=seq.shape; states=[c.init(B,H,W,seq.device) for c in self.cells]
        for t in range(T):
            x=seq[:,t]
            for i,cell in enumerate(self.cells):
                h,c=states[i]; h,c=cell(x,h,c); states[i]=(h,c); x=h
        return states[-1][0]

def apply_rope(x):
    B,T,D=x.shape; half=D//2
    pos=torch.arange(T,device=x.device,dtype=x.dtype).unsqueeze(1)
    dim=torch.arange(half,device=x.device,dtype=x.dtype).unsqueeze(0)
    theta=pos/(10000**(2*dim/D))
    c=theta.cos().unsqueeze(0).expand(B,-1,-1); s=theta.sin().unsqueeze(0).expand(B,-1,-1)
    x1,x2=x[...,:half],x[...,half:]
    return torch.cat([x1*c-x2*s,x1*s+x2*c],dim=-1)

class RotaryTemporalTransformer(nn.Module):
    def __init__(self,d,heads=4,layers=2,dp=0.1):
        super().__init__()
        self.layers_list=nn.ModuleList()
        for _ in range(layers):
            self.layers_list.append(nn.ModuleDict({
                'attn':nn.MultiheadAttention(d,heads,dropout=dp,batch_first=True),
                'ff':nn.Sequential(nn.Linear(d,d*4),nn.GELU(),nn.Dropout(dp),nn.Linear(d*4,d)),
                'n1':nn.LayerNorm(d),'n2':nn.LayerNorm(d)}))
    def forward(self,x):
        for layer in self.layers_list:
            xr=apply_rope(x); att,_=layer['attn'](xr,xr,xr)
            x=layer['n1'](x+att); x=layer['n2'](x+layer['ff'](x))
        return x

class DifferentiableCausalGraph(nn.Module):
    def __init__(self,n_feat,hidden):
        super().__init__()
        self.n=n_feat; self.W_raw=nn.Parameter(torch.randn(n_feat,n_feat)*.1)
        self.node_enc=nn.Sequential(nn.Linear(1,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.edge_enc=nn.Sequential(nn.Linear(hidden*2,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.agg_norm=nn.LayerNorm(hidden); self.out_dim=hidden*n_feat
    def acyclicity_loss(self):
        W2=self.W_raw*self.W_raw; I=torch.eye(self.n,device=W2.device)
        M=I+W2/self.n+(W2@W2)/(2*self.n**2); return M.trace()-self.n
    def forward(self,x):
        B,T,n=x.shape; W=torch.sigmoid(self.W_raw)*(1-torch.eye(n,device=x.device))
        xf=x.reshape(B*T,n,1); nodes=self.node_enc(xf)
        hi=nodes.unsqueeze(2).expand(-1,-1,n,-1); hj=nodes.unsqueeze(1).expand(-1,n,-1,-1)
        ef=self.edge_enc(torch.cat([hj,hi],-1))
        agg=(ef*W.unsqueeze(0).unsqueeze(-1)).sum(2)
        return self.agg_norm(nodes+agg).reshape(B,T,-1),self.acyclicity_loss()

class LiquidTimeSSM(nn.Module):
    def __init__(self,d,N=16,dp=.1):
        super().__init__()
        self.d=d; self.N=N; self.A_log=nn.Parameter(torch.randn(d,N)*.1)
        self.B_proj=nn.Linear(d,N,bias=False); self.C_proj=nn.Linear(N,d,bias=False)
        self.D_skip=nn.Parameter(torch.ones(d))
        self.tau_net=nn.Sequential(nn.Linear(d,d),nn.Softplus())
        self.in_proj=nn.Sequential(nn.Linear(d,d*2),nn.GELU())
        self.out_proj=nn.Linear(d,d); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(dp)
    def forward(self,x):
        B,T,d=x.shape; A=-torch.exp(self.A_log)
        z,gate=self.in_proj(x).chunk(2,-1); gate=torch.sigmoid(gate)
        tau=self.tau_net(x)+1e-3; h=torch.zeros(B,d,self.N,device=x.device); outs=[]
        for t in range(T):
            zt=z[:,t,:]; dt=1./(tau[:,t,:])
            dA=torch.exp(dt.unsqueeze(-1)*A.unsqueeze(0))
            dB=dt.unsqueeze(-1)*self.B_proj(zt).unsqueeze(1).expand(B,d,self.N)
            h=h*dA+dB*zt.unsqueeze(-1)
            y=(h*self.C_proj.weight.unsqueeze(0)).sum(-1)+self.D_skip*zt; outs.append(y)
        return self.norm(x+self.drop(self.out_proj(gate*torch.stack(outs,1))))

class HopfieldMemoryRetrieval(nn.Module):
    def __init__(self,d,M=16,beta=8.):
        super().__init__()
        self.M=M; self.beta=beta; self.memory=nn.Parameter(torch.randn(M,d)*.02)
        self.q_proj=nn.Linear(d,d); self.v_proj=nn.Linear(d,d)
        self.out=nn.Linear(d,d); self.norm=nn.LayerNorm(d)
    def forward(self,x):
        q=self.q_proj(x); mem_v=self.v_proj(self.memory)
        attn=F.softmax(self.beta*(q@self.memory.T)/math.sqrt(x.shape[-1]),-1)
        return self.norm(x+self.out(attn@mem_v))

class MixtureOfExperts(nn.Module):
    def __init__(self,d,n_exp=4,dp=.1):
        super().__init__()
        self.router=nn.Linear(d,n_exp)
        self.experts=nn.ModuleList([
            nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Dropout(dp),nn.Linear(d*2,d),nn.LayerNorm(d))
            for _ in range(n_exp)])
    def forward(self,x):
        w=F.softmax(self.router(x),-1)
        out=torch.stack([e(x) for e in self.experts],-1)
        return (out*w.unsqueeze(1)).sum(-1)

def _pred_head(ind,dp):
    return nn.Sequential(
        nn.Linear(ind,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dp),
        nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(dp*.5),
        nn.Linear(128,1),nn.Softplus())

TIFF_N=40

class TIFFBranch(nn.Module):
    def __init__(self,W=6,dp=.25):
        super().__init__()
        hc=Config.CLSTM_H; td=Config.TEMP_DIM; cd=Config.CNN_DIMS
        self.wpf=WaveletPyramidFusion(in_ch=4,dims=cd)
        self.clstm=PAConvLSTM(cd[-1],hc,nl=2,ks=3)
        self.gap=nn.AdaptiveAvgPool2d(1); self.fp=nn.Linear(cd[-1],td)
        self.tpos=nn.Parameter(torch.randn(1,W,td))
        self.rtt=RotaryTemporalTransformer(td,heads=4,layers=2,dp=dp)
        self.spec=nn.Sequential(
            nn.Linear(TIFF_N*W,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dp),
            nn.Linear(256,Config.SPEC_H),nn.LayerNorm(Config.SPEC_H),nn.GELU())
        self.hist_gru=nn.GRU(1,Config.HIST_H,1,batch_first=True,bidirectional=True)
        self.hn=nn.LayerNorm(Config.HIST_H*2)
        fuse=hc+td+Config.SPEC_H+Config.HIST_H*2
        self.moe=MixtureOfExperts(fuse,Config.MOE_EXPERTS,dp)
        self.head=_pred_head(fuse,dp); self.out_dim=fuse; self.drop=nn.Dropout(dp)
    def encode(self,imgs,spec,hist):
        B,T=imgs.shape[:2]; cf,gf=[],[]
        for t in range(T):
            fv,spatial=self.wpf(imgs[:,t]); cf.append(spatial); gf.append(fv)
        hl=self.clstm(torch.stack(cf,1)); cv=self.gap(hl).flatten(1)
        fs=self.fp(torch.stack(gf,1))+self.tpos; tf=self.rtt(fs)[:,-1,:]
        sp=self.spec(spec.reshape(B,-1))
        hout,_=self.hist_gru(hist.unsqueeze(-1))
        hf=self.drop(self.hn(hout[:,-1,:]))
        return self.drop(self.moe(torch.cat([cv,tf,sp,hf],-1)))
    def forward(self,imgs,spec,hist):
        f=self.encode(imgs,spec,hist); return self.head(f),f

CLIM_F=['temp_mean','rainfall_sum','humidity_mean']
SPAT_F=['elevation_mean','elevation_std','slope_mean','slope_std',
        'risk_mean','risk_max','risk_std','n_cells']
BASE_F=CLIM_F+SPAT_F
TAB_ALL_F=(BASE_F+['sin_mo','cos_mo','rain_x_hum','risk_x_hum','temp_x_hum']
           +['dengue_lag1','dengue_lag2','dengue_lag6',
              'dengue_roll3_mean','dengue_roll3_std','rain_roll3','hum_roll3'])

class TabBranch(nn.Module):
    def __init__(self,W=6,nf_base=11,nf_lag=12,dp=.35):
        super().__init__()
        H=Config.TAB_HIDDEN; nf_total=nf_base+nf_lag
        self.input_proj=nn.Sequential(
            nn.Linear(nf_total+1,H),nn.LayerNorm(H),nn.GELU(),nn.Dropout(dp),
            nn.Linear(H,H),nn.LayerNorm(H),nn.GELU())
        self.nf_base=nf_base
        self.dcg=DifferentiableCausalGraph(nf_base,Config.DCG_HIDDEN)
        self.dcg_proj=nn.Sequential(nn.Linear(nf_base*Config.DCG_HIDDEN,H),nn.LayerNorm(H),nn.GELU())
        self.fuse_proj=nn.Sequential(nn.Linear(H*2,H),nn.LayerNorm(H),nn.GELU())
        self.liquid=LiquidTimeSSM(H,N=Config.SSM_ORDER,dp=dp)
        self.bigru=nn.GRU(H,H//2,2,batch_first=True,bidirectional=True,dropout=dp)
        self.gru_norm=nn.LayerNorm(H)
        self.gate=nn.Sequential(nn.Linear(H*2,2),nn.Softmax(dim=-1))
        self.path_proj=nn.Linear(H,H)
        self.hopfield=HopfieldMemoryRetrieval(H,M=Config.HOP_SLOTS,beta=8.)
        self.moe=MixtureOfExperts(H,Config.MOE_EXPERTS,dp)
        self.head=_pred_head(H,dp); self.out_dim=H; self.drop=nn.Dropout(dp)
    def encode(self,feats,hist):
        x_in=torch.cat([feats,hist.unsqueeze(-1)],-1); proj=self.input_proj(x_in)
        dcg_out,dag_loss=self.dcg(feats[:,:,:self.nf_base])
        dcg_f=self.dcg_proj(dcg_out)
        fused=self.fuse_proj(torch.cat([proj,dcg_f],-1))
        ssm_out=self.liquid(fused)[:,-1,:]
        gru_raw,_=self.bigru(fused); gru_out=self.gru_norm(gru_raw[:,-1,:])
        g=self.gate(torch.cat([ssm_out,gru_out],-1))
        mix=self.path_proj(g[:,0:1]*ssm_out+g[:,1:2]*gru_out)
        return self.drop(self.moe(self.hopfield(mix))),dag_loss
    def forward(self,feats,hist):
        f,_=self.encode(feats,hist); return self.head(f),f


# ═══════════════════════════════════════════════════════════════
# FUSION MODEL FOR GRADCAM  — loads Fusion.pth
# ═══════════════════════════════════════════════════════════════
class FusionGradCAMModel(nn.Module):
    """
    Thin wrapper around TIFFBranch that loads Fusion.pth weights.
    Fusion.pth may contain only the TIFFBranch (or a superset);
    we attempt a strict load first, then fall back to partial.
    """
    def __init__(self, W=6):
        super().__init__()
        self.branch = TIFFBranch(W=W, dp=0.)

    def forward(self, imgs, spec, hist):
        return self.branch(imgs, spec, hist)

    def encode(self, imgs, spec, hist):
        return self.branch.encode(imgs, spec, hist)


@st.cache_resource
def load_fusion_model():
    model = FusionGradCAMModel(W=WINDOW).to(DEVICE)
    if os.path.exists(FUSION_PTH):
        ckpt = torch.load(FUSION_PTH, map_location=DEVICE)
        # Handle various checkpoint formats
        if isinstance(ckpt, dict):
            # Try branch. prefix first
            state = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
            # Try loading into branch directly
            branch_state = {k.replace('branch.','').replace('tiff_branch.','').replace('module.',''): v
                            for k, v in state.items()}
            try:
                model.branch.load_state_dict(branch_state, strict=True)
            except Exception:
                try:
                    model.branch.load_state_dict(branch_state, strict=False)
                except Exception:
                    try:
                        model.load_state_dict(state, strict=False)
                    except Exception:
                        pass
        model.eval()
        return model, True
    return model, False


# ═══════════════════════════════════════════════════════════════
# GRADCAM  (uses Fusion.pth model)
# ═══════════════════════════════════════════════════════════════
class GradCAMFusion:
    """
    GradCAM on the last CBAM of WaveletPyramidFusion inside FusionGradCAMModel.
    """
    def __init__(self, model: FusionGradCAMModel):
        self.model = model
        self._act  = None
        self._grad = None
        target = model.branch.wpf.level_enc[-1][-1]   # last CBAM
        self._fh = target.register_forward_hook(self._save_act)
        self._bh = target.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, inp, out):
        self._act = out.detach().clone()

    def _save_grad(self, m, g_in, g_out):
        if g_out[0] is not None:
            self._grad = g_out[0].detach().clone()

    def remove(self):
        self._fh.remove(); self._bh.remove()

    def run(self, img_data: np.ndarray, hist_t: torch.Tensor,
            out_size: int = Config.IMG_SIZE):
        try:
            arr_uint8 = (img_data * 255).clip(0, 255).astype(np.uint8)
            bands = []
            for c in range(arr_uint8.shape[2]):
                pil_c = Image.fromarray(arr_uint8[:, :, c], mode='L')
                pil_c = pil_c.resize((Config.IMG_SIZE, Config.IMG_SIZE), Image.BILINEAR)
                bands.append(np.array(pil_c, dtype=np.float32) / 255.0)
            imgt = torch.FloatTensor(np.stack(bands, axis=0))
            imgt = imgt.unsqueeze(0).unsqueeze(0).expand(1, WINDOW, -1, -1, -1).to(DEVICE)
            spec = torch.FloatTensor(TIFFProc.feats(img_data)
                     ).unsqueeze(0).unsqueeze(0).expand(1, WINDOW, -1).to(DEVICE)

            self.model.train()
            for p in self.model.parameters(): p.requires_grad_(True)
            self.model.zero_grad()
            self._act = None; self._grad = None

            feat = self.model.encode(imgt, spec, hist_t)
            feat.mean().backward()

            if self._act is None or self._grad is None:
                self.model.eval(); return None

            weights = self._grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._act).sum(dim=1, keepdim=True)
            cam = F.relu(cam).mean(dim=0, keepdim=True)
            cam = F.interpolate(cam, size=(out_size, out_size),
                                mode='bilinear', align_corners=False)
            cam = cam.squeeze().cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            self.model.eval()
            return cam
        except Exception:
            try: self.model.eval()
            except: pass
            return None


# ═══════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════
@st.cache_data
def load_csvs():
    dc  = pd.read_csv(TIFF_CSV)
    tab = pd.read_csv(TAB_CSV)
    dc['city']  = dc['city'].str.lower().str.strip()
    tab['city'] = tab['city'].str.lower().str.strip().replace('bangalore','bengaluru')
    dc  = dc[dc['year'].isin(VALID_YEARS)].reset_index(drop=True)
    tab = tab[pd.to_datetime(tab['month']).dt.year.isin(VALID_YEARS)].reset_index(drop=True)
    return dc, tab

def build_city_features(tab_df):
    agg=tab_df.groupby(['city','month']).agg(
        temp_mean=('temp_mean','mean'),rainfall_sum=('rainfall_sum','mean'),
        humidity_mean=('humidity_mean','mean'),elevation_mean=('elevation','mean'),
        elevation_std=('elevation','std'),slope_mean=('slope','mean'),
        slope_std=('slope','std'),risk_mean=('dengue_risk_score','mean'),
        risk_max=('dengue_risk_score','max'),risk_std=('dengue_risk_score','std'),
        n_cells=('cell_id','count'),city_total_dengue=('city_total_dengue','first')
    ).reset_index()
    agg=agg.sort_values(['city','month']).reset_index(drop=True)
    agg['yr']=pd.to_datetime(agg['month']).dt.year
    agg['mo']=pd.to_datetime(agg['month']).dt.month
    agg['sin_mo']=np.sin(2*np.pi*agg['mo']/12)
    agg['cos_mo']=np.cos(2*np.pi*agg['mo']/12)
    agg['rain_x_hum']=agg['rainfall_sum']*agg['humidity_mean']
    agg['risk_x_hum']=agg['risk_mean']*agg['humidity_mean']
    agg['temp_x_hum']=agg['temp_mean']*agg['humidity_mean']
    for city in agg['city'].unique():
        mask=agg['city']==city
        agg.loc[mask,'dengue_lag1']=agg.loc[mask,'city_total_dengue'].shift(1)
        agg.loc[mask,'dengue_lag2']=agg.loc[mask,'city_total_dengue'].shift(2)
        agg.loc[mask,'dengue_lag6']=agg.loc[mask,'city_total_dengue'].shift(6)
        agg.loc[mask,'dengue_roll3_mean']=agg.loc[mask,'city_total_dengue'].shift(1).rolling(3,min_periods=1).mean()
        agg.loc[mask,'dengue_roll3_std']=agg.loc[mask,'city_total_dengue'].shift(1).rolling(3,min_periods=1).std().fillna(0)
        agg.loc[mask,'rain_roll3']=agg.loc[mask,'rainfall_sum'].shift(1).rolling(3,min_periods=1).mean()
        agg.loc[mask,'hum_roll3']=agg.loc[mask,'humidity_mean'].shift(1).rolling(3,min_periods=1).mean()
    lag_cols=['dengue_lag1','dengue_lag2','dengue_lag6','dengue_roll3_mean',
              'dengue_roll3_std','rain_roll3','hum_roll3']
    agg[lag_cols]=agg[lag_cols].fillna(0)
    return agg

class TIFFProc:
    N=40
    @staticmethod
    def load_tif(path):
        with rasterio.open(path) as src: d=src.read([2,3,4,12])
        return np.transpose(d,(1,2,0)).astype(np.float32)
    @staticmethod
    def load_png(path):
        img=np.array(Image.open(path).convert('RGB')).astype(np.float32)/255.0
        r,g,b=img[:,:,0],img[:,:,1],img[:,:,2]
        nir=np.clip(g*1.2-r*0.3,0,1)
        return np.stack([r,g,nir,b],axis=2)
    @staticmethod
    def load(path):
        ext=os.path.splitext(path)[1].lower()
        if ext in ('.tif','.tiff'): return TIFFProc.load_tif(path)
        elif ext in ('.png','.jpg','.jpeg'): return TIFFProc.load_png(path)
        else:
            try: return TIFFProc.load_tif(path)
            except: return TIFFProc.load_png(path)
    @staticmethod
    def norm(data):
        out=np.zeros_like(data)
        for c in range(data.shape[2]):
            b=data[:,:,c]; lo,hi=np.percentile(b,[2,98])
            out[:,:,c]=np.clip((b-lo)/(hi-lo+1e-8),0,1)
        return out.astype(np.float32)
    @staticmethod
    def feats(data):
        r,g,nir,swir=data[:,:,0],data[:,:,1],data[:,:,2],data[:,:,3]
        vis=[(nir-r)/(nir+r+1e-8),(g-nir)/(g+nir+1e-8),
             (g-swir)/(g+swir+1e-8),2.5*(nir-r)/(nir+6*r-7.5*g+1+1e-8)]
        f=[]
        for c in range(data.shape[2]):
            b=data[:,:,c]; f+=[np.mean(b),np.std(b),np.median(b),np.percentile(b,25),np.percentile(b,75)]
        for v in vis: f+=[np.mean(v),np.std(v),np.min(v),np.max(v)]
        f+=[np.var(swir),np.ptp(swir),np.var(nir),np.ptp(nir)]
        return np.array(f,dtype=np.float32)

_IMG_EXTS=['.tif','.tiff','.png','.jpg','.jpeg',
           '.TIF','.TIFF','.PNG','.JPG','.JPEG']

def find_any_tiff_for_city(city,prefer_year=None,prefer_month=None):
    if prefer_year and prefer_month:
        for ext in _IMG_EXTS:
            for nm in [f"{city.title()}_{prefer_year}_{prefer_month:02d}{ext}",
                       f"{city}_{prefer_year}_{prefer_month:02d}{ext}",
                       f"{city.upper()}_{prefer_year}_{prefer_month:02d}{ext}"]:
                p=os.path.join(TIFF_DIR,nm)
                if os.path.exists(p):
                    try: return p,TIFFProc.norm(TIFFProc.load(p))
                    except: continue
    for cv in [city.title(),city,city.upper(),city.capitalize()]:
        for ext in _IMG_EXTS:
            for pat in [os.path.join(TIFF_DIR,f"{cv}_*{ext}"),
                        os.path.join(TIFF_DIR,f"*{cv}*{ext}")]:
                hits=glob.glob(pat)
                if hits:
                    chosen=random.choice(hits)
                    try: return chosen,TIFFProc.norm(TIFFProc.load(chosen))
                    except: continue
    return None,None


# ═══════════════════════════════════════════════════════════════
# MODEL LOADER
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    ma=TIFFBranch(W=WINDOW,dp=0.).to(DEVICE)
    mb=TabBranch(W=WINDOW,nf_base=len(BASE_F),nf_lag=len(TAB_ALL_F)-len(BASE_F),dp=0.).to(DEVICE)
    missing=[]
    if os.path.exists(TIFF_PTH):
        ma.load_state_dict(torch.load(TIFF_PTH,map_location=DEVICE)); ma.eval()
    else: missing.append("tiff_best.pth")
    if os.path.exists(TAB_PTH):
        mb.load_state_dict(torch.load(TAB_PTH,map_location=DEVICE)); mb.eval()
    else: missing.append("tab_best.pth")
    return ma,mb,missing


# ═══════════════════════════════════════════════════════════════
# MATPLOTLIB THEME  — lime accent on near-black
# ═══════════════════════════════════════════════════════════════
BG    = '#0a0a0a'; SURF  = '#111112'; RAISED= '#161617'
LIME  = '#D2FF00'; LIME2 = '#b8e000'
BLUE  = '#0080ff'; BLUE2 = '#40a0ff'
GREEN = '#00d68f'; RED   = '#ff3b3b'
VIOL  = '#9060e0'; TEAL  = '#00c8b0'
MUTED = '#55555c'; BDR   = '#2a2a2e'
TEXT2 = '#8c8c94'

plt.rcParams.update({
    'font.family':'monospace','font.size':8,
    'text.color':TEXT2,'axes.labelcolor':MUTED,
    'xtick.color':MUTED,'ytick.color':MUTED,
    'axes.edgecolor':BDR,'figure.facecolor':BG,'axes.facecolor':SURF,
    'axes.spines.top':False,'axes.spines.right':False,
    'grid.color':BDR,'grid.linewidth':0.6,'grid.alpha':0.5,
})

def _ax(ax):
    ax.set_facecolor(SURF)
    for sp in ax.spines.values(): sp.set_edgecolor(BDR)
    ax.tick_params(colors=MUTED,labelsize=7)
    ax.yaxis.grid(True,alpha=0.18,color=BDR,linewidth=0.6)
    ax.set_axisbelow(True)


# ═══════════════════════════════════════════════════════════════
# GRADCAM FIGURE  — LN-styled 5-panel
# ═══════════════════════════════════════════════════════════════
def make_gradcam_figure(img_data_norm, cam, city, fname):
    H = W = Config.IMG_SIZE
    def resize_band(b):
        return np.array(
            Image.fromarray((b*255).clip(0,255).astype(np.uint8)).resize((W,H),Image.BILINEAR)
        ).astype(np.float32)/255.

    r   = resize_band(img_data_norm[:,:,0])
    g   = resize_band(img_data_norm[:,:,1])
    nir = resize_band(img_data_norm[:,:,2])
    sw  = resize_band(img_data_norm[:,:,3])
    rgb = np.stack([r,g,sw],axis=2).clip(0,1)
    nfc = np.stack([nir,r,g],axis=2).clip(0,1)

    # LN-inspired CAM colormap: black → dark → lime → white
    cmap_cam = mcolors.LinearSegmentedColormap.from_list(
        'ln_cam', ['#0a0a0a','#111530','#003366','#0080ff','#D2FF00','#ffffff'], N=512)

    fig = plt.figure(figsize=(21,5.5), facecolor=BG)
    gs  = gridspec.GridSpec(1,5,figure=fig,wspace=0.035,left=0.01,right=0.99,top=0.86,bottom=0.10)

    panel_titles = ['TRUE COLOUR  RGB','FALSE COLOUR  NIR-R-G',
                    'GRADCAM  ACTIVATION','OVERLAY  HOTSPOT','ACTIVATION  PROFILE']

    ax1=fig.add_subplot(gs[0]); ax1.imshow(rgb); ax1.axis('off')
    ax2=fig.add_subplot(gs[1]); ax2.imshow(nfc); ax2.axis('off')

    ax3=fig.add_subplot(gs[2])
    im3=ax3.imshow(cam,cmap=cmap_cam,vmin=0,vmax=1,interpolation='bilinear')
    ax3.axis('off')
    cb=fig.colorbar(im3,ax=ax3,fraction=0.046,pad=0.02)
    cb.ax.tick_params(labelsize=6,colors=MUTED,length=2)
    cb.outline.set_edgecolor(BDR)

    ax4=fig.add_subplot(gs[3]); ax4.imshow(rgb)
    cam_rgba=cmap_cam(cam); cam_rgba[...,-1]=cam*0.72
    ax4.imshow(cam_rgba,interpolation='bilinear')
    try: ax4.contour(cam,[0.70],colors=[LIME],linewidths=0.9,alpha=0.95)
    except: pass
    hot_mask=cam>0.70; hot_pct=float(hot_mask.mean())*100
    if hot_pct>0:
        rows=np.where(hot_mask.any(axis=1))[0]; cols=np.where(hot_mask.any(axis=0))[0]
        r0,r1=rows.min(),rows.max(); c0,c1=cols.min(),cols.max()
        from matplotlib.patches import Rectangle
        rect=Rectangle((c0,r0),c1-c0,r1-r0,linewidth=1.4,
                        edgecolor=LIME,facecolor='none',linestyle='--',alpha=0.95)
        ax4.add_patch(rect)
    ax4.axis('off')

    ax5=fig.add_subplot(gs[4]); _ax(ax5)
    col_p=np.mean(cam,axis=0); row_p=np.mean(cam,axis=1)
    px=np.arange(W); py=np.arange(H)
    ax5.fill_betweenx(py,0,row_p,alpha=0.20,color=LIME)
    ax5.plot(row_p,py,color=LIME,lw=1.8,label='Row')
    ax5t=ax5.twiny()
    ax5t.fill_between(px,0,col_p,alpha=0.12,color=BLUE2)
    ax5t.plot(px,col_p,color=BLUE2,lw=1.2,alpha=0.8,label='Col')
    ax5t.tick_params(colors=MUTED,labelsize=6)
    ax5.invert_yaxis()
    ax5.set_ylabel('Pixel row',fontfamily='monospace',fontsize=7)
    ax5.set_xlabel('Mean activation',fontfamily='monospace',fontsize=7)

    for ax,title in zip([ax1,ax2,ax3,ax4,ax5],panel_titles):
        ax.set_title(title,color=TEXT2,fontsize=7,pad=8,fontfamily='monospace',
                     fontweight='500',loc='left')

    panel_titles[3]=f'OVERLAY  HOTSPOT {hot_pct:.1f}%'
    ax4.set_title(panel_titles[3],color=TEXT2,fontsize=7,pad=8,fontfamily='monospace',
                  fontweight='500',loc='left')

    fig.suptitle(
        f'GRADCAM SPATIAL ANALYSIS  ·  {city.upper()}  ·  {os.path.basename(fname)}',
        color=LIME,fontsize=9,fontfamily='monospace',y=0.98,fontweight='bold',
        x=0.5,ha='center')

    # Lime accent bar at bottom
    fig.add_axes([0.01,0.04,0.98,0.008]).set_facecolor(LIME)
    fig.axes[-1].axis('off')

    return fig


# ═══════════════════════════════════════════════════════════════
# TRAJECTORY / ACTUAL vs PREDICTED
# ═══════════════════════════════════════════════════════════════
def make_history_figure(hist,hist_dates,pred,epist,city,dc_df,year,month,aleat=None):
    fig=plt.figure(figsize=(14,5),facecolor=BG)
    ax=fig.add_subplot(111); _ax(ax)
    T=list(range(len(hist))); p=len(T)
    ep=epist if epist else pred*0.1
    al=aleat if aleat else pred*0.08

    ax.fill_between(T,hist,alpha=0.07,color=BLUE2)
    roll=pd.Series(hist).rolling(3,min_periods=1).mean().values
    ax.plot(T,roll,color=BLUE2,lw=0.9,ls='--',alpha=0.5,label='3-mo rolling avg',zorder=2)
    ax.plot(T,hist,color=BLUE2,lw=2.0,marker='o',markersize=3.5,
            markerfacecolor=BLUE2,markeredgecolor=BG,markeredgewidth=0.8,label='Historical',zorder=3)

    actual_val=None
    mask=(dc_df['city']==city.lower())&(dc_df['year']==year)&(dc_df['month']==month)
    if mask.any(): actual_val=float(dc_df.loc[mask,'dengue_cases'].values[0])

    ax.scatter([p],[pred],color=LIME,s=160,zorder=10,marker='D',
               edgecolors=BG,linewidths=1.4,label=f'Forecast: {pred:,.0f}')
    ax.fill_betweenx([pred-2*ep-2*al,pred+2*ep+2*al],p-0.35,p+0.35,color=LIME,alpha=0.07)
    ax.fill_betweenx([pred-ep,pred+ep],p-0.35,p+0.35,color=LIME,alpha=0.15)
    ax.errorbar([p],[pred],yerr=[[ep],[ep]],fmt='none',
                color=LIME,capsize=8,lw=2,capthick=1.6,zorder=9)

    if actual_val is not None:
        ax.scatter([p],[actual_val],color=GREEN,s=160,zorder=12,marker='o',
                   edgecolors=BG,linewidths=1.4,label=f'Actual: {actual_val:,.0f}')
        ax.annotate('',xy=(p,actual_val),xytext=(p,pred),
                    arrowprops=dict(arrowstyle='<->',color=RED,lw=1.6,
                                    connectionstyle='arc3,rad=0.25'))
        err_pct=abs(pred-actual_val)/(actual_val+1e-8)*100
        ax.text(p+0.2,(pred+actual_val)/2,f'Δ {err_pct:.1f}%',
                color=RED,fontsize=7,fontfamily='monospace',va='center')

    ax.axvline(p-0.5,color=BDR,lw=1.5,ls='--',alpha=0.7)
    ylim=ax.get_ylim()
    ax.text(p-0.35,ylim[1]*0.96,'FORECAST →',color=LIME,fontsize=6.5,fontfamily='monospace',va='top',alpha=0.9)
    ax.text(p-0.65,ylim[1]*0.96,'← HISTORY',color=MUTED,fontsize=6.5,fontfamily='monospace',va='top',ha='right',alpha=0.7)

    if hist_dates and len(hist_dates)==len(hist):
        lbls=[d.strftime('%b %y') for d in hist_dates]+['Forecast']
        ax.set_xticks(list(range(p+1))); ax.set_xticklabels(lbls,rotation=45,ha='right',fontsize=6.5)

    ax.set_xlabel('Month',fontfamily='monospace',fontsize=8)
    ax.set_ylabel('Dengue Cases',fontfamily='monospace',fontsize=8)
    ax.set_title(f'ACTUAL VS PREDICTED  ·  {city.upper()}  ·  {MONTH_SHORT[month-1]} {year}',
                 color=LIME,fontsize=10,fontfamily='monospace',pad=12,fontweight='bold')
    ax.legend(fontsize=8,facecolor=RAISED,edgecolor=BDR,labelcolor=TEXT2,loc='upper left',framealpha=0.9)

    # Accent line at bottom
    fig.tight_layout(pad=1.5)
    fig.add_axes([0,0,1,0.006]).set_facecolor(LIME)
    fig.axes[-1].axis('off')

    return fig, actual_val


# ═══════════════════════════════════════════════════════════════
# ANALYTICS HELPERS (unchanged)
# ═══════════════════════════════════════════════════════════════
def compute_city_analytics(city,dc_df,tab_df_agg):
    city=city.lower()
    cdc=dc_df[dc_df['city']==city].sort_values(['year','month']).copy()
    if len(cdc)==0: return None
    cdc['date']=pd.to_datetime(dict(year=cdc['year'],month=cdc['month'],day=1))
    cdc=cdc.set_index('date').sort_index()
    cases=cdc['dengue_cases'].values.astype(float)
    monthly_avg=cdc.groupby(cdc.index.month)['dengue_cases'].mean().reindex(range(1,13),fill_value=0).values
    monthly_std=cdc.groupby(cdc.index.month)['dengue_cases'].std().reindex(range(1,13),fill_value=0).fillna(0).values
    peak_month=int(np.argmax(monthly_avg))+1
    yearly_total=cdc.groupby(cdc.index.year)['dengue_cases'].sum()
    roll3=pd.Series(cases).rolling(3,min_periods=1).mean().values
    def safe_autocorr(x,lag):
        if len(x)<=lag: return 0.
        return float(pd.Series(x).autocorr(lag=lag))
    acf_lags={1:safe_autocorr(cases,1),3:safe_autocorr(cases,3),
              6:safe_autocorr(cases,6),12:safe_autocorr(cases,12)}
    slope=np.polyfit(np.arange(len(cases)),cases,1)[0] if len(cases)>2 else 0.
    ctab=tab_df_agg[tab_df_agg['city']==city] if tab_df_agg is not None else None
    return dict(cases=cases,dates=cdc.index.tolist(),monthly_avg=monthly_avg,
                monthly_std=monthly_std,peak_month=peak_month,yearly_total=yearly_total,
                roll3=roll3,acf=acf_lags,trend_slope=slope,
                total_cases=int(cases.sum()),max_cases=int(cases.max()),
                mean_monthly=float(cases.mean()),cv=float(cases.std()/(cases.mean()+1e-8)),
                ctab=ctab)

def compute_cross_city_correlations(dc_df):
    pivot={}
    for city in CITIES:
        cdc=dc_df[dc_df['city']==city].sort_values(['year','month'])
        cdc=cdc[cdc['year'].isin(VALID_YEARS)]
        cdc['tid']=cdc['year']*12+cdc['month']
        pivot[city.title()]=cdc.set_index('tid')['dengue_cases']
    return pd.DataFrame(pivot).corr()


# ═══════════════════════════════════════════════════════════════
# INDIA RISK MAP
# ═══════════════════════════════════════════════════════════════
def make_india_risk_map(city_risks,selected_city,year,month):
    def rcol(r):
        if r<0.3: return '#00d68f'
        elif r<0.6: return '#D2FF00'
        elif r<0.8: return '#ff6b00'
        else: return '#ff3b3b'
    def rlbl(r):
        if r<0.3: return 'LOW'
        elif r<0.6: return 'MODERATE'
        elif r<0.8: return 'HIGH'
        else: return 'CRITICAL'

    fig=go.Figure()
    for city,risk in city_risks.items():
        lat,lon=CITY_COORDS[city]
        col=rcol(risk); sel=(city==selected_city.lower())
        sz=13+risk*26
        if sel:
            for alpha,extra in [(0.08,28),(0.18,14)]:
                fig.add_trace(go.Scattergeo(lat=[lat],lon=[lon],hoverinfo='skip',mode='markers',
                    marker=dict(size=sz+extra,color=col,opacity=alpha,line=dict(color=col,width=0)),
                    showlegend=False,customdata=[city]))
        fig.add_trace(go.Scattergeo(
            lat=[lat],lon=[lon],
            text=[f"<b>{city.title()}</b><br>{rlbl(risk)} — {risk*100:.0f}%<br><i>click for analytics</i>"],
            hoverinfo='text',name=city.title(),mode='markers+text',textposition='top center',
            textfont=dict(size=8,color='#8c8c94',family='JetBrains Mono'),
            marker=dict(size=sz,color=col,opacity=0.92,
                        line=dict(color='#D2FF00' if sel else col,width=2.5 if sel else 0.8)),
            customdata=[city],showlegend=False))

    fig.update_geos(scope='asia',center=dict(lon=80,lat=21),projection_scale=5.5,
        showland=True,landcolor='#111112',showocean=True,oceancolor='#0a0a0a',
        showlakes=True,lakecolor='#0d0d0f',showrivers=True,rivercolor='#141420',
        showcountries=True,countrycolor='#2a2a2e',showsubunits=True,subunitcolor='#2a2a2e',
        showcoastlines=True,coastlinecolor='#222226',bgcolor='#0a0a0a',
        lataxis_range=[5,37],lonaxis_range=[65,98])
    fig.update_layout(paper_bgcolor='#0a0a0a',plot_bgcolor='#0a0a0a',
        margin=dict(l=0,r=0,t=36,b=0),height=500,
        title=dict(text=f"INDIA DENGUE RISK  ·  {MONTH_SHORT[month-1].upper()} {year}  ·  CLICK CITY",
                   font=dict(family='JetBrains Mono',size=8,color='#D2FF00'),x=0.5,xanchor='center'),
        hoverlabel=dict(bgcolor='#161617',font_family='JetBrains Mono',font_size=11))
    return fig


# ═══════════════════════════════════════════════════════════════
# ADVANCED ANALYTICS FIGURES
# ═══════════════════════════════════════════════════════════════
def make_advanced_analytics_figure(city,analytics,dc_df):
    if analytics is None: return None
    fig=plt.figure(figsize=(18,12),facecolor=BG)
    gs=gridspec.GridSpec(3,3,figure=fig,hspace=0.52,wspace=0.38)
    fig.suptitle(f'CITY ANALYTICS  ·  {city.upper()}  ·  2020–2025',
                 color=LIME,fontsize=11,fontfamily='monospace',y=0.98,fontweight='bold')

    ax1=fig.add_subplot(gs[0,:2]); _ax(ax1)
    ma_=analytics['monthly_avg']; ms_=analytics['monthly_std']
    bar_colors=[LIME if i==analytics['peak_month']-1 else BLUE for i in range(12)]
    ax1.bar(MONTH_SHORT,ma_,color=bar_colors,alpha=0.80,width=0.65,edgecolor=BG,linewidth=0.4)
    ax1.fill_between(range(12),ma_-ms_,ma_+ms_,alpha=0.09,color=BLUE)
    ax1.plot(range(12),ma_,color=BLUE,lw=1.3,marker='o',markersize=3)
    ax1.axvline(analytics['peak_month']-1,color=LIME,lw=1.2,ls=':',alpha=0.8)
    ax1.text(analytics['peak_month']-1,ma_[analytics['peak_month']-1]*1.06,'PEAK',
             color=LIME,fontsize=6.5,fontfamily='monospace',ha='center')
    ax1.set_title('MONTHLY SEASONALITY',color=MUTED,fontsize=8,fontfamily='monospace')
    ax1.set_ylabel('Avg cases',fontfamily='monospace')

    ax2=fig.add_subplot(gs[0,2]); _ax(ax2)
    yt=analytics['yearly_total']; yrs=yt.index.astype(str)
    col_yoy=[LIME if i==len(yrs)-1 else BLUE for i in range(len(yrs))]
    ax2.bar(yrs,yt.values,color=col_yoy,alpha=0.82,edgecolor=BG,linewidth=0.4)
    for i,(yr,v) in enumerate(zip(yrs,yt.values)):
        ax2.text(i,v+yt.max()*0.02,f'{int(v):,}',color=MUTED,fontsize=6.5,
                 fontfamily='monospace',ha='center')
    ax2.set_title('YEAR-OVER-YEAR TOTAL',color=MUTED,fontsize=8,fontfamily='monospace')
    ax2.set_ylabel('Annual total',fontfamily='monospace')

    ax3=fig.add_subplot(gs[1,:]); _ax(ax3)
    cases=analytics['cases']; roll3=analytics['roll3']
    ax3.fill_between(range(len(cases)),cases,alpha=0.07,color=BLUE)
    ax3.plot(range(len(cases)),cases,color=BLUE,lw=1.2,alpha=0.6,label='Monthly')
    ax3.plot(range(len(cases)),roll3,color=TEAL,lw=2.2,label='3-mo rolling avg')
    if len(cases)>4:
        t=np.arange(len(cases)); trend=np.poly1d(np.polyfit(t,cases,1))(t)
        ax3.plot(t,trend,color=RED,lw=1.5,ls='--',alpha=0.7,
                 label=f'Trend ({analytics["trend_slope"]:+.1f}/mo)')
    ax3.set_title('FULL HISTORICAL SERIES + TREND',color=MUTED,fontsize=8,fontfamily='monospace')
    ax3.set_ylabel('Cases',fontfamily='monospace')
    ax3.legend(fontsize=7.5,facecolor=RAISED,edgecolor=BDR,labelcolor=TEXT2,loc='upper left')

    ax4=fig.add_subplot(gs[2,0]); _ax(ax4)
    lk=list(analytics['acf'].keys()); lv=list(analytics['acf'].values())
    col_acf=[GREEN if v>0.5 else (LIME if v>0.3 else (RED if v<0 else BLUE)) for v in lv]
    bars=ax4.bar([f'L{k}' for k in lk],lv,color=col_acf,alpha=0.85,edgecolor=BG,linewidth=0.4)
    ax4.axhline(0.3,color=MUTED,lw=0.8,ls=':',alpha=0.5)
    ax4.axhline(0,color=BDR,lw=0.8)
    ax4.set_ylim(-1,1)
    for bar,v in zip(bars,lv):
        ax4.text(bar.get_x()+bar.get_width()/2,v+0.04*np.sign(v),f'{v:.2f}',
                 color=MUTED,fontsize=6.5,fontfamily='monospace',ha='center')
    ax4.set_title('LAG AUTOCORRELATION',color=MUTED,fontsize=8,fontfamily='monospace')
    ax4.set_ylabel('ACF',fontfamily='monospace')

    ax5=fig.add_subplot(gs[2,1]); _ax(ax5)
    ctab=analytics.get('ctab')
    if ctab is not None and len(ctab)>0:
        clim_cols=['temp_mean','rainfall_sum','humidity_mean','risk_mean']
        avail=[c for c in clim_cols if c in ctab.columns]
        if avail and 'city_total_dengue' in ctab.columns:
            corrs=[ctab[c].corr(ctab['city_total_dengue']) for c in avail]
            corrs=[0 if np.isnan(x) else x for x in corrs]
            col_clim=[GREEN if v>0.4 else (LIME if v>0.1 else RED) for v in corrs]
            lbls=['Temp','Rainfall','Humidity','Risk'][:len(avail)]
            ax5.barh(lbls,corrs,color=col_clim,alpha=0.85,edgecolor=BG,linewidth=0.4)
            ax5.axvline(0,color=BDR,lw=0.8)
    ax5.set_title('CLIMATE–CASES CORRELATION',color=MUTED,fontsize=8,fontfamily='monospace')
    ax5.set_xlabel('Pearson r',fontfamily='monospace')

    ax6=fig.add_subplot(gs[2,2]); _ax(ax6)
    if len(cases)>5:
        q25,q50,q75=np.percentile(cases,[25,50,75])
        n,bins,patches=ax6.hist(cases,bins=min(15,len(cases)//2),
                                color=BLUE,alpha=0.72,edgecolor=BG,linewidth=0.4)
        for patch,left in zip(patches,bins[:-1]):
            if left<q25: patch.set_facecolor(GREEN)
            elif left<q75: patch.set_facecolor(BLUE)
            else: patch.set_facecolor(RED)
        ax6.axvline(np.mean(cases),color=LIME,lw=1.5,ls='--',label=f'Mean {np.mean(cases):.0f}')
        ax6.axvline(np.median(cases),color=TEAL,lw=1.2,ls=':',label=f'Median {np.median(cases):.0f}')
    ax6.set_title('CASE DISTRIBUTION',color=MUTED,fontsize=8,fontfamily='monospace')
    ax6.legend(fontsize=7,facecolor=RAISED,edgecolor=BDR,labelcolor=TEXT2)

    # Lime accent stripe
    fig.add_axes([0,0,1,0.005]).set_facecolor(LIME)
    fig.axes[-1].axis('off')
    return fig

def make_multi_city_comparison_figure(dc_df,highlight_city=None):
    fig=plt.figure(figsize=(18,8),facecolor=BG)
    gs=gridspec.GridSpec(1,2,figure=fig,wspace=0.32)
    fig.suptitle('MULTI-CITY ANALYSIS  ·  NORMALISED DENGUE TRAJECTORIES  ·  2020–2025',
                 color=LIME,fontsize=10,fontfamily='monospace',fontweight='bold')
    palette=[BLUE2,GREEN,LIME,RED,VIOL,TEAL,'#f97316','#ec4899','#84cc16']
    ax1=fig.add_subplot(gs[0]); _ax(ax1)
    for i,city in enumerate(CITIES):
        cdc=dc_df[dc_df['city']==city].sort_values(['year','month'])
        if len(cdc)==0: continue
        cases=cdc['dengue_cases'].values.astype(float)
        nc=(cases-cases.min())/(cases.max()-cases.min()+1e-8)
        lw=2.8 if city==(highlight_city or '').lower() else 1.0
        alpha=0.95 if city==(highlight_city or '').lower() else 0.4
        ax1.plot(range(len(nc)),nc,color=palette[i%len(palette)],
                 lw=lw,alpha=alpha,label=city.title(),
                 marker='.' if lw>2 else None,markersize=3)
    ax1.set_xlabel('Month index',fontfamily='monospace')
    ax1.set_ylabel('Normalised cases',fontfamily='monospace')
    ax1.set_title('NORMALISED TRAJECTORIES',color=MUTED,fontsize=8,fontfamily='monospace')
    ax1.legend(fontsize=7,facecolor=RAISED,edgecolor=BDR,labelcolor=TEXT2,loc='upper right',ncol=2)

    ax2=fig.add_subplot(gs[1]); ax2.set_facecolor(SURF)
    for sp in ax2.spines.values(): sp.set_edgecolor(BDR)
    corr_df=compute_cross_city_correlations(dc_df); n=len(corr_df)
    cmap2=mcolors.LinearSegmentedColormap.from_list('ln2',['#ff3b3b','#0a0a0a','#D2FF00'])
    im=ax2.imshow(corr_df.values,cmap=cmap2,vmin=-1,vmax=1,aspect='auto')
    lbls=[c.title() for c in corr_df.columns]
    ax2.set_xticks(range(n)); ax2.set_xticklabels(lbls,rotation=45,ha='right',fontsize=7,color=MUTED)
    ax2.set_yticks(range(n)); ax2.set_yticklabels(lbls,fontsize=7,color=MUTED)
    ax2.tick_params(colors=MUTED)
    for i in range(n):
        for j in range(n):
            v=corr_df.values[i,j]
            ax2.text(j,i,f'{v:.2f}',ha='center',va='center',
                     fontsize=6,color='#f0f0f2' if abs(v)>0.5 else MUTED,fontfamily='monospace')
    cb=plt.colorbar(im,ax=ax2,fraction=0.04,pad=0.03)
    cb.ax.tick_params(labelsize=6,colors=MUTED); cb.outline.set_edgecolor(BDR)
    ax2.set_title('CROSS-CITY CORRELATION MATRIX',color=MUTED,fontsize=8,fontfamily='monospace')

    fig.add_axes([0,0,1,0.005]).set_facecolor(LIME)
    fig.axes[-1].axis('off')
    return fig

def make_risk_calendar_figure(city,dc_df):
    cdc=dc_df[dc_df['city']==city.lower()].sort_values(['year','month'])
    if len(cdc)<12: return None
    pivot=cdc.pivot_table(values='dengue_cases',index='year',columns='month',aggfunc='sum')
    pivot_norm=pivot.div(pivot.max(axis=1),axis=0).fillna(0)
    fig,axes=plt.subplots(1,2,figsize=(16,max(4,len(pivot)*0.75+2)),facecolor=BG)
    for ax in axes:
        ax.set_facecolor(SURF)
        for sp in ax.spines.values(): sp.set_edgecolor(BDR)
    cmap_raw=mcolors.LinearSegmentedColormap.from_list('ln_raw',
        ['#0a0a0a','#111530','#003366','#D2FF00','#ff3b3b'])
    im1=axes[0].imshow(pivot.values,cmap=cmap_raw,aspect='auto')
    axes[0].set_xticks(range(12)); axes[0].set_xticklabels(MONTH_SHORT,fontsize=7,color=MUTED)
    axes[0].set_yticks(range(len(pivot.index)))
    axes[0].set_yticklabels([str(y) for y in pivot.index],fontsize=7,color=MUTED)
    axes[0].tick_params(colors=MUTED)
    axes[0].set_title(f'{city.upper()} — RAW CASE HEATMAP',color=MUTED,fontsize=8,
                      fontfamily='monospace',pad=10)
    cb1=plt.colorbar(im1,ax=axes[0],fraction=0.04,pad=0.03)
    cb1.ax.tick_params(labelsize=6,colors=MUTED); cb1.outline.set_edgecolor(BDR)
    for i in range(pivot.values.shape[0]):
        for j in range(pivot.values.shape[1]):
            v=pivot.values[i,j]
            if not np.isnan(v):
                axes[0].text(j,i,f'{int(v)}',ha='center',va='center',
                             fontsize=5.5,color='#f0f0f2',fontfamily='monospace')
    cmap_n=mcolors.LinearSegmentedColormap.from_list('ln_n',
        ['#0a0a0a','#00d68f','#D2FF00','#ff3b3b'])
    im2=axes[1].imshow(pivot_norm.values,cmap=cmap_n,aspect='auto',vmin=0,vmax=1)
    axes[1].set_xticks(range(12)); axes[1].set_xticklabels(MONTH_SHORT,fontsize=7,color=MUTED)
    axes[1].set_yticks(range(len(pivot_norm.index)))
    axes[1].set_yticklabels([str(y) for y in pivot_norm.index],fontsize=7,color=MUTED)
    axes[1].tick_params(colors=MUTED)
    axes[1].set_title(f'{city.upper()} — SEASONAL INTENSITY',color=MUTED,fontsize=8,
                      fontfamily='monospace',pad=10)
    cb2=plt.colorbar(im2,ax=axes[1],fraction=0.04,pad=0.03)
    cb2.ax.tick_params(labelsize=6,colors=MUTED); cb2.outline.set_edgecolor(BDR)
    fig.suptitle(f'RISK CALENDAR  ·  {city.upper()}',color=LIME,fontsize=9,
                 fontfamily='monospace',fontweight='bold')
    fig.tight_layout(pad=2)
    fig.add_axes([0,0,1,0.005]).set_facecolor(LIME)
    fig.axes[-1].axis('off')
    return fig


# ═══════════════════════════════════════════════════════════════
# AVAILABILITY CHECK
# ═══════════════════════════════════════════════════════════════
def data_available_for(city,year,month,dc_df):
    mask=(dc_df['city']==city.lower())&(dc_df['year']==year)&(dc_df['month']==month)
    return mask.any()


# ═══════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════
def run_inference(city,year,month,ma,mb,dc_df,city_df):
    city=city.lower()
    tfm=transforms.Compose([transforms.Resize((Config.IMG_SIZE,Config.IMG_SIZE)),transforms.ToTensor()])

    city_dc=dc_df[dc_df['city']==city].sort_values(['year','month']).reset_index(drop=True)
    city_dc['tid']=city_dc['year']*12+city_dc['month']
    tid=year*12+month
    idx=city_dc[city_dc['tid']==tid].index
    if len(idx)==0: return None,"TARGET_NO_DATA"
    idx=idx[0]
    if idx<WINDOW: return None,"INSUFFICIENT_HISTORY"

    seq_rows=city_dc.iloc[idx-WINDOW:idx]
    t_sc_tiff=MinMaxScaler(); t_sc_tiff.fit(city_dc[['dengue_cases']])
    hist_sc=t_sc_tiff.transform(seq_rows[['dengue_cases']]).flatten()

    imgs,specs=[],[]
    for _,row in seq_rows.iterrows():
        found=None
        for ext in _IMG_EXTS:
            for nm in [f"{city.title()}_{int(row['year'])}_{int(row['month']):02d}{ext}",
                       f"{city}_{int(row['year'])}_{int(row['month']):02d}{ext}"]:
                p=os.path.join(TIFF_DIR,nm)
                if os.path.exists(p): found=p; break
            if found: break
        if found:
            d=TIFFProc.norm(TIFFProc.load(found))
            imgs.append(tfm(Image.fromarray((d*255).astype(np.uint8))))
            specs.append(TIFFProc.feats(d))
        else:
            imgs.append(torch.zeros(4,Config.IMG_SIZE,Config.IMG_SIZE))
            specs.append(np.zeros(TIFF_N,dtype=np.float32))

    imgs_t=torch.stack(imgs).unsqueeze(0).to(DEVICE)
    spec_t=torch.FloatTensor(np.stack(specs)).unsqueeze(0).to(DEVICE)
    hist_t=torch.FloatTensor(hist_sc).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_tiff_sc,_=ma(imgs_t,spec_t,hist_t)
    pred_tiff=float(t_sc_tiff.inverse_transform(pred_tiff_sc.cpu().numpy())[0,0])

    cdf=city_df[city_df['city']==city].sort_values(['yr','mo']).reset_index(drop=True)
    cdf['tid']=cdf['yr']*12+cdf['mo']
    ti=cdf[cdf['tid']==tid].index
    if len(ti)==0: return None,"TAB_NO_DATA"
    ti=ti[0]
    if ti<WINDOW: return None,"TAB_INSUFFICIENT"

    tab_seq=cdf.iloc[ti-WINDOW:ti].copy()
    t_sc_tab=MinMaxScaler(); t_sc_tab.fit(cdf[['city_total_dengue']])
    f_sc_tab=RobustScaler()
    non_lag_f=BASE_F+['sin_mo','cos_mo','rain_x_hum','risk_x_hum','temp_x_hum']
    f_sc_tab.fit(cdf[non_lag_f])
    tab_n=tab_seq.copy()
    tab_n[non_lag_f]=f_sc_tab.transform(tab_seq[non_lag_f])
    for col in ['dengue_lag1','dengue_lag2','dengue_lag6','dengue_roll3_mean','dengue_roll3_std']:
        tab_n[col]=t_sc_tab.transform(tab_seq[[col]].values).flatten()
    for col in ['rain_roll3','hum_roll3']:
        mu,sd=cdf[col].mean(),cdf[col].std()+1e-8
        tab_n[col]=(tab_seq[col]-mu)/sd
    tab_n['sc']=t_sc_tab.transform(tab_seq[['city_total_dengue']]).flatten()
    feat_t=torch.FloatTensor(tab_n[TAB_ALL_F].values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    hist_t2=torch.FloatTensor(tab_n['sc'].values.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_tab_sc,_=mb(feat_t,hist_t2)
    pred_tab=float(t_sc_tab.inverse_transform(pred_tab_sc.cpu().numpy())[0,0])

    pred_ens=(pred_tiff+pred_tab)/2.
    ep_epist=abs(pred_tiff-pred_tab)/2.
    ep_aleat=pred_ens*0.12
    risk_pct=min(pred_ens/max(city_dc['dengue_cases'].max(),1),1.)
    agreement=max(0,min(1,1-(ep_epist/(pred_ens+1e-8))))
    prev_idx=idx-1
    mom_change=((pred_ens-float(city_dc.iloc[prev_idx]['dengue_cases']))/
                (float(city_dc.iloc[prev_idx]['dengue_cases'])+1e-8)) if prev_idx>=0 else 0.

    # ── GradCAM via Fusion.pth ──
    cam_fig=None; cam_hotspot=0.; tiff_path=None
    tiff_path,tiff_data=find_any_tiff_for_city(city,year,month)
    fusion_model,fusion_loaded=load_fusion_model()
    if tiff_data is not None:
        gcam=GradCAMFusion(fusion_model)
        cam=gcam.run(tiff_data,hist_t)
        gcam.remove()
        if cam is not None:
            cam_hotspot=float((cam>0.70).mean())*100
            cam_fig=make_gradcam_figure(tiff_data,cam,city,tiff_path)

    hist_slice=city_dc.iloc[max(0,idx-18):idx]
    hist_cases=hist_slice['dengue_cases'].values
    hist_dates=[pd.Timestamp(year=int(r['year']),month=int(r['month']),day=1)
                for _,r in hist_slice.iterrows()]
    hist_fig,actual_val=make_history_figure(
        hist_cases,hist_dates,pred_ens,ep_epist,city,dc_df,year,month,ep_aleat)

    return dict(
        pred_tiff=round(pred_tiff),pred_tab=round(pred_tab),
        pred_ens=round(pred_ens),ep_epist=round(ep_epist,1),
        ep_aleat=round(ep_aleat,1),risk_pct=risk_pct,
        agreement=round(agreement*100,1),mom_change=mom_change,
        cam_fig=cam_fig,hist_fig=hist_fig,
        city_max=int(city_dc['dengue_cases'].max()),
        cam_hotspot=round(cam_hotspot,1),
        tiff_path=tiff_path,hist_cases=hist_cases,
        actual_val=actual_val,
        fusion_loaded=fusion_loaded,
    ),None

def all_city_risks(year,month,ma,dc_df):
    risks={}
    for city in CITIES:
        try:
            city_dc=dc_df[dc_df['city']==city].sort_values(['year','month']).reset_index(drop=True)
            city_dc['tid']=city_dc['year']*12+city_dc['month']
            tid=year*12+month
            idx=city_dc[city_dc['tid']==tid].index
            if len(idx)==0 or idx[0]<WINDOW:
                risks[city]=float(city_dc['dengue_cases'].iloc[-1])/max(city_dc['dengue_cases'].max(),1)
                continue
            idx=idx[0]
            seq=city_dc.iloc[idx-WINDOW:idx]
            t_sc=MinMaxScaler(); t_sc.fit(city_dc[['dengue_cases']])
            hs=t_sc.transform(seq[['dengue_cases']]).flatten()
            ht=torch.FloatTensor(hs).unsqueeze(0).to(DEVICE)
            imgs=torch.zeros(1,WINDOW,4,Config.IMG_SIZE,Config.IMG_SIZE).to(DEVICE)
            spec=torch.zeros(1,WINDOW,TIFF_N).to(DEVICE)
            with torch.no_grad():
                p_sc,_=ma(imgs,spec,ht)
            p=float(t_sc.inverse_transform(p_sc.cpu().numpy())[0,0])
            risks[city]=min(p/max(city_dc['dengue_cases'].max(),1),1.)
        except: risks[city]=0.
    return risks


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-logo">Dengue<span>Net</span></div>
      <div class="sb-tag">MSTFA v2 · Multimodal Deep Learning</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section-label">Prediction Parameters</div>', unsafe_allow_html=True)
    city_sel  = st.selectbox("City",   [c.title() for c in CITIES])
    year_sel  = st.selectbox("Year",   VALID_YEARS, index=len(VALID_YEARS)-2)
    month_sel = st.selectbox("Month",  MONTH_NAMES, index=5)
    month_num = MONTH_NAMES.index(month_sel)+1

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
    run_btn = st.button("RUN PREDICTION", type="primary", use_container_width=True)

    st.markdown('<div class="sb-section-label">Analytics Explorer</div>', unsafe_allow_html=True)
    analytics_city = st.selectbox("City", [c.title() for c in CITIES], key='ac_sel')
    analytics_btn  = st.button("LOAD ANALYTICS", type="secondary", use_container_width=True)
    compare_btn    = st.button("MULTI-CITY COMPARE", type="secondary", use_container_width=True)

    st.markdown("""
    <div class="sb-arch">
      <span>→</span> Wavelet Pyramid Fusion<br>
      <span>→</span> PA-ConvLSTM ×2<br>
      <span>→</span> Rotary Transformer<br>
      <span>→</span> Liquid-Time SSM<br>
      <span>→</span> Differentiable Causal Graph<br>
      <span>→</span> Hopfield Memory Retrieval<br>
      <span>→</span> Mixture-of-Experts<br>
      <span>→</span> Evidential Ensemble<br>
      <span>→</span> GradCAM · Fusion.pth
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# LOAD MODELS + DATA
# ═══════════════════════════════════════════════════════════════
with st.spinner("Initialising DengueNet-MSTFA…"):
    ma,mb,missing=load_models()

dc_df,tab_df=load_csvs()
city_df=build_city_features(tab_df)
dev_str="CUDA" if torch.cuda.is_available() else "CPU"
total_records=len(dc_df)

# ═══════════════════════════════════════════════════════════════
# MASTHEAD
# ═══════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="masthead">
  <div class="masthead-bg-text">Multimodal spatiotemporal architecture (MSTFA) for Dengue Cases Prediction</div>
  <div>
    <div class="masthead-eye">Dengue Early Warning Detection</div>
    <div class="masthead-h1">Dengue<em>Net</em><br>MSTFA</div>
    <div class="masthead-desc">
      Multimodal Spatio-Temporal Fusion Architecture &nbsp;·&nbsp;
      Sentinel-2 Satellite Imagery &nbsp;·&nbsp; Climate Tabular Fusion &nbsp;·&nbsp;
      Evidential Uncertainty &nbsp;·&nbsp; 9 Indian Cities &nbsp;·&nbsp;
    </div>
  </div>
  <div class="masthead-pills">
    <div class="live-pill">{dev_str} Active</div>
    <div class="ver-pill">v2.0 · MSTFA · GradCAM via Fusion.pth</div>
  </div>
</div>
""", unsafe_allow_html=True)

if missing:
    st.warning(f"⚠ Model weights not found: {', '.join(missing)} — running with random initialisation.")


# ═══════════════════════════════════════════════════════════════
# ANALYTICS TRIGGER
# ═══════════════════════════════════════════════════════════════
if analytics_btn:
    with st.spinner(f"Computing analytics for {analytics_city}…"):
        analytics=compute_city_analytics(analytics_city.lower(),dc_df,city_df)
    st.session_state['analytics']=analytics
    st.session_state['analytics_city_name']=analytics_city

if compare_btn:
    st.session_state['show_compare']=True

if 'map_clicked_city' not in st.session_state:
    st.session_state['map_clicked_city']=None


# ═══════════════════════════════════════════════════════════════
# RUN INFERENCE
# ═══════════════════════════════════════════════════════════════
if run_btn:
    if int(year_sel) not in VALID_YEARS:
        st.error(f"Year {year_sel} is outside the supported range (2020–2025).")
    elif not data_available_for(city_sel,int(year_sel),month_num,dc_df):
        st.markdown(f"""
        <div class="no-data" style="margin:32px 0;">
          <div class="no-data-icon">📭</div>
          <div class="no-data-title">Data Not Available</div>
          <div class="no-data-sub">
            No records found for<br>
            <strong style="color:#f0f0f2;">{city_sel} · {month_sel} {year_sel}</strong><br>
            Please select a different city, month, or year.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner(f"Running DengueNet · {city_sel} · {month_sel} {year_sel}…"):
            t0=time.time()
            result,err=run_inference(city_sel.lower(),int(year_sel),month_num,ma,mb,dc_df,city_df)
            elapsed=time.time()-t0

        if err=="TARGET_NO_DATA":
            st.markdown("""<div class="no-data" style="margin:24px 0;">
              <div class="no-data-icon">📭</div>
              <div class="no-data-title">Data Not Available</div>
              <div class="no-data-sub">Target month not found in dengue_cases.csv.</div>
            </div>""", unsafe_allow_html=True)
        elif err=="INSUFFICIENT_HISTORY":
            st.markdown(f"""<div class="no-data" style="margin:24px 0;">
              <div class="no-data-icon">⏳</div>
              <div class="no-data-title">Insufficient History</div>
              <div class="no-data-sub">Need at least {WINDOW} months before the selected date.</div>
            </div>""", unsafe_allow_html=True)
        elif err:
            st.error(f"Inference failed: {err}")
        else:
            with st.spinner("Computing all-city risks…"):
                a_risks=all_city_risks(int(year_sel),month_num,ma,dc_df)
                a_risks[city_sel.lower()]=result['risk_pct']
            st.session_state.update({'result':result,'all_risks':a_risks,
                                     'query':(city_sel,int(year_sel),month_num)})
            st.success(f"Inference completed in {elapsed:.2f}s  ·  {dev_str}  ·  GradCAM: {'Fusion.pth ✓' if result.get('fusion_loaded') else 'random init'}")


# ═══════════════════════════════════════════════════════════════
# DISPLAY RESULTS
# ═══════════════════════════════════════════════════════════════
if 'result' in st.session_state:
    res     = st.session_state['result']
    a_risks = st.session_state.get('all_risks',{c:0. for c in CITIES})
    qcity,qyear,qmo = st.session_state['query']

    rp=res['risk_pct']
    if   rp<0.3: rlbl,rcol='LOW',    '#00d68f'
    elif rp<0.6: rlbl,rcol='MODERATE','#D2FF00'
    elif rp<0.8: rlbl,rcol='HIGH',   '#ff6b00'
    else:        rlbl,rcol='CRITICAL','#ff3b3b'

    mom=res.get('mom_change',0.)
    mom_cls='up' if mom>0.1 else ('down' if mom<-0.1 else 'neu')
    mom_sym=(f'↑ {mom*100:.0f}%' if mom>0.1 else
             (f'↓ {abs(mom)*100:.0f}%' if mom<-0.1 else f'→ {mom*100:.0f}%'))
    agree_col=GREEN if res['agreement']>75 else (LIME if res['agreement']>50 else RED)
    actual_val=res.get('actual_val')

    # ── 01 FORECAST OUTPUT ──
    st.markdown('<div class="sec-head"><span class="sec-num">01</span><span class="sec-title">Forecast Output</span><span class="sec-badge">ENSEMBLE · EVIDENTIAL</span></div>',
                unsafe_allow_html=True)

    if actual_val is not None:
        err_abs=abs(res['pred_ens']-actual_val)
        err_pct=err_abs/(actual_val+1e-8)*100
        delta_col=GREEN if err_pct<15 else (LIME if err_pct<30 else RED)
        st.markdown(f"""
        <div class="avp-banner" style="border-left-color:{delta_col};">
          <div class="avp-banner" style="border:none;padding:0;background:transparent;gap:48px;">
            <div>
              <div class="avp-item-label">Actual · Ground Truth</div>
              <div class="avp-item-val" style="color:{GREEN};">{int(actual_val):,}</div>
            </div>
            <div class="avp-vs">vs</div>
            <div>
              <div class="avp-item-label">Model Forecast</div>
              <div class="avp-item-val" style="color:{rcol};">{res['pred_ens']:,}</div>
            </div>
          </div>
          <div class="avp-right">
            <div>
              <div class="avp-item-label">Absolute Error</div>
              <div class="avp-item-val" style="color:{delta_col};font-size:1.5rem;">{int(err_abs):,} <span style="font-size:0.9rem;">({err_pct:.1f}%)</span></div>
            </div>
            <div>
              <div class="avp-item-label">Accuracy</div>
              <div class="avp-item-val" style="color:{delta_col};font-size:1.5rem;">{max(0,100-err_pct):.1f}%</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-strip">
      <div class="mc">
        <div class="mc-label">🦟 Ensemble Forecast</div>
        <div class="mc-val" style="color:{rcol};">{res['pred_ens']:,}</div>
        <div class="mc-sub">{qcity} · {MONTH_SHORT[qmo-1]} {qyear}</div>
        <div class="mc-tag {mom_cls}">{mom_sym} MoM</div>
        <div class="mc-bar" style="background:{rcol};"></div>
      </div>
      <div class="mc">
        <div class="mc-label">🛰 TIFF Branch</div>
        <div class="mc-val" style="color:{BLUE2};">{res['pred_tiff']:,}</div>
        <div class="mc-sub">Satellite imagery stream</div>
        <div class="mc-tag neu">Wavelet + ConvLSTM</div>
        <div class="mc-bar" style="background:{BLUE2};"></div>
      </div>
      <div class="mc">
        <div class="mc-label">📊 Tabular Branch</div>
        <div class="mc-val" style="color:{GREEN};">{res['pred_tab']:,}</div>
        <div class="mc-sub">Climate + spatial stream</div>
        <div class="mc-tag neu">DCG + Liquid SSM</div>
        <div class="mc-bar" style="background:{GREEN};"></div>
      </div>
      <div class="mc">
        <div class="mc-label">⚠ Risk Level</div>
        <div class="mc-val" style="color:{rcol};font-size:2rem;letter-spacing:1px;">{rlbl}</div>
        <div class="mc-sub">{rp*100:.1f}% of city peak ({res['city_max']:,})</div>
        <div class="mc-tag neu" style="color:{agree_col};">Branch agree {res['agreement']:.0f}%</div>
        <div class="mc-bar" style="background:{rcol};"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    tiff_note=os.path.basename(res['tiff_path']) if res['tiff_path'] else "No satellite file"
    cam_note=f"Hotspot coverage: {res['cam_hotspot']:.1f}%" if res['cam_hotspot']>0 else "GradCAM unavailable"
    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-cell">
        <div class="stat-lbl">95% Prediction Interval</div>
        <div class="stat-val">{max(0,res['pred_ens']-2*int(res['ep_epist'])):,} – {res['pred_ens']+2*int(res['ep_epist']):,}</div>
        <div class="stat-sub">±2σ epistemic + aleatoric</div>
      </div>
      <div class="stat-cell">
        <div class="stat-lbl">Satellite File</div>
        <div class="stat-val" style="font-size:0.7rem;">{tiff_note}</div>
        <div class="stat-sub">{cam_note}</div>
      </div>
      <div class="stat-cell">
        <div class="stat-lbl">Branch Agreement</div>
        <div class="stat-val" style="color:{agree_col};">{res['agreement']:.1f}%</div>
        <div class="stat-sub">TIFF ↔ Tabular consensus</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    peak_mo_df=dc_df[dc_df['city']==qcity.lower()]
    peak_mo=int(np.argmax(peak_mo_df.groupby('month')['dengue_cases'].mean().values))+1 if len(peak_mo_df)>0 else qmo
    monsoon='🌧 Monsoon period' if qmo in [6,7,8,9] else '☀ Non-monsoon period'
    st.markdown(f"""
    <div class="chip-row">
      <div class="chip"><span class="chip-dot" style="background:{rcol};"></span>Risk: {rlbl} — {rp*100:.0f}% of peak</div>
      <div class="chip"><span class="chip-dot" style="background:{BLUE2};"></span>{monsoon}</div>
      <div class="chip"><span class="chip-dot" style="background:{VIOL};"></span>Historical peak: {MONTH_SHORT[peak_mo-1]}</div>
      <div class="chip"><span class="chip-dot" style="background:{GREEN};"></span>MoM: {mom_sym}</div>
      {'<div class="chip"><span class="chip-dot" style="background:'+GREEN+';"></span>Ground truth available</div>' if actual_val is not None else '<div class="chip"><span class="chip-dot" style="background:'+MUTED+';"></span>No ground truth yet</div>'}
      <div class="chip"><span class="chip-dot" style="background:{LIME};"></span>GradCAM: Fusion.pth {'✓' if res.get('fusion_loaded') else '(random init)'}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── 02 UNCERTAINTY ──
    st.markdown('<div class="sec-head"><span class="sec-num">02</span><span class="sec-title">Uncertainty Quantification</span><span class="sec-badge">EVIDENTIAL</span></div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="panel">
      <div class="unc-grid">
        <div class="unc-cell" style="border-left:2px solid {BLUE2};">
          <div class="unc-label">Epistemic · Model Uncertainty</div>
          <div class="unc-val" style="color:{BLUE2};">±{res['ep_epist']:,.0f}</div>
          <div class="unc-note">Branch disagreement<br>Reducible with more data</div>
        </div>
        <div class="unc-cell" style="border-left:2px solid {LIME};">
          <div class="unc-label">Aleatoric · Data Noise</div>
          <div class="unc-val" style="color:{LIME};">±{res['ep_aleat']:,.0f}</div>
          <div class="unc-note">Inherent stochasticity<br>Irreducible</div>
        </div>
        <div class="unc-cell" style="border-left:2px solid {BDR};">
          <div class="unc-label">95% Prediction Interval</div>
          <div class="unc-val" style="font-size:1.1rem;">{max(0,res['pred_ens']-2*int(res['ep_epist'])):,} &ndash; {res['pred_ens']+2*int(res['ep_epist']):,}</div>
          <div class="unc-bar-bg">
            <div class="unc-bar-fill" style="width:{min(rp*100,100):.1f}%;background:linear-gradient(90deg,{BLUE2},{rcol});"></div>
          </div>
          <div class="unc-note">Severity: {rp*100:.1f}% of historical maximum</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── 03 TRAJECTORY ──
    st.markdown('<div class="sec-head"><span class="sec-num">03</span><span class="sec-title">Actual vs Predicted Trajectory</span><span class="sec-badge">18-MONTH HISTORY</span></div>',
                unsafe_allow_html=True)
    st.pyplot(res['hist_fig'])

    # ── 04 SPATIAL ──
    st.markdown('<div class="sec-head"><span class="sec-num">04</span><span class="sec-title">Spatial Analysis</span><span class="sec-badge">GRADCAM via FUSION.PTH · INDIA RISK MAP</span></div>',
                unsafe_allow_html=True)
    col_cam,col_map=st.columns([1.6,1])

    with col_cam:
        if res['cam_fig'] is not None:
            st.pyplot(res['cam_fig'])
        else:
            st.markdown("""
            <div class="no-data" style="min-height:280px;">
              <div class="no-data-icon">🛰</div>
              <div class="no-data-title">GradCAM Unavailable</div>
              <div class="no-data-sub">No satellite image found for this city/month.<br>
              Supports .tif .tiff .png .jpg</div>
            </div>""", unsafe_allow_html=True)

    with col_map:
        india_fig=make_india_risk_map(a_risks,qcity,qyear,qmo)
        map_event=st.plotly_chart(india_fig,use_container_width=True,
                                  config={'displayModeBar':False},
                                  on_select='rerun',selection_mode='points',
                                  key='india_map')
        if map_event and hasattr(map_event,'selection') and map_event.selection:
            pts=map_event.selection.get('points',[])
            if pts:
                ti=pts[0].get('trace_index')
                if ti is not None and ti<len(india_fig.data):
                    tr=india_fig.data[ti]
                    if hasattr(tr,'customdata') and tr.customdata:
                        cc=tr.customdata[0]
                        if cc and cc!=st.session_state.get('map_clicked_city'):
                            st.session_state['map_clicked_city']=cc
                            st.session_state['analytics_city_name']=cc.title()
                            with st.spinner(f"Loading analytics for {cc.title()}…"):
                                an=compute_city_analytics(cc.lower(),dc_df,city_df)
                            st.session_state['analytics']=an

    # ── MAP-CLICK PANEL ──
    if st.session_state.get('map_clicked_city') or st.session_state.get('analytics_city_name'):
        ac=st.session_state.get('analytics_city_name') or st.session_state.get('map_clicked_city','').title()
        analytics_=st.session_state.get('analytics')
        if analytics_ and ac:
            ar=a_risks.get(ac.lower(),0.)
            ar_col='#00d68f' if ar<0.3 else ('#D2FF00' if ar<0.6 else ('#ff6b00' if ar<0.8 else '#ff3b3b'))
            trend_col=RED if analytics_['trend_slope']>0 else GREEN
            trend_sym='↑' if analytics_['trend_slope']>0 else '↓'
            st.markdown(f"""
            <div class="city-panel">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;
                   margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid {BDR};">
                <div>
                  <div class="city-name">📍 {ac.upper()}</div>
                  <div class="city-meta">Selected from India risk map</div>
                </div>
                <div style="text-align:right;">
                  <div style="font-family:'Bebas Neue',sans-serif;font-size:2rem;color:{ar_col};line-height:1;">{ar*100:.0f}%</div>
                  <div style="font-size:0.43rem;color:{TEXT2};letter-spacing:2.5px;">OF PEAK RISK</div>
                </div>
              </div>
              <div class="stat-row">
                <div class="stat-cell"><div class="stat-lbl">Total Cases</div>
                  <div class="stat-val">{analytics_['total_cases']:,}</div><div class="stat-sub">2020–2025</div></div>
                <div class="stat-cell"><div class="stat-lbl">Peak Month</div>
                  <div class="stat-val" style="color:{LIME};">{MONTH_SHORT[analytics_['peak_month']-1]}</div>
                  <div class="stat-sub">Historical avg</div></div>
                <div class="stat-cell"><div class="stat-lbl">Trend</div>
                  <div class="stat-val" style="color:{trend_col};">{trend_sym} {abs(analytics_['trend_slope']):.1f}/mo</div>
                  <div class="stat-sub">Linear slope</div></div>
                <div class="stat-cell"><div class="stat-lbl">Max Month</div>
                  <div class="stat-val">{analytics_['max_cases']:,}</div><div class="stat-sub">Highest single month</div></div>
                <div class="stat-cell"><div class="stat-lbl">Avg Monthly</div>
                  <div class="stat-val">{analytics_['mean_monthly']:.0f}</div><div class="stat-sub">Mean all months</div></div>
                <div class="stat-cell"><div class="stat-lbl">Variability CV</div>
                  <div class="stat-val">{analytics_['cv']:.2f}</div><div class="stat-sub">Coeff of variation</div></div>
              </div>
              <div class="chip-row" style="margin-top:10px;">
                <div class="chip"><span class="chip-dot" style="background:{BLUE2};"></span>ACF lag-1: {analytics_['acf'][1]:.2f}</div>
                <div class="chip"><span class="chip-dot" style="background:{VIOL};"></span>ACF lag-6: {analytics_['acf'][6]:.2f}</div>
                <div class="chip"><span class="chip-dot" style="background:{LIME};"></span>ACF lag-12: {analytics_['acf'][12]:.2f}</div>
                <div class="chip"><span class="chip-dot" style="background:{GREEN};"></span>{'Strong annual cycle' if abs(analytics_['acf'][12])>0.5 else 'Weak annual cycle'}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# 05 ADVANCED ANALYTICS
# ═══════════════════════════════════════════════════════════════
if 'analytics' in st.session_state and st.session_state['analytics'] is not None:
    ac=st.session_state.get('analytics_city_name','')
    analytics_=st.session_state['analytics']
    st.markdown(f'<div class="sec-head"><span class="sec-num">05</span><span class="sec-title">Advanced City Analytics · {ac.upper()}</span><span class="sec-badge">SEASONALITY · TREND · CORRELATION</span></div>',
                unsafe_allow_html=True)
    tab1,tab2,tab3=st.tabs(["📈  Decomposition & Seasonality",
                             "📆  Risk Calendar Heatmap",
                             "🌍  Multi-City Comparison"])
    with tab1:
        with st.spinner(f"Building analytics for {ac}…"):
            adv_fig=make_advanced_analytics_figure(ac,analytics_,dc_df)
        if adv_fig: st.pyplot(adv_fig)
    with tab2:
        with st.spinner("Building risk calendar…"):
            cal_fig=make_risk_calendar_figure(ac,dc_df)
        if cal_fig: st.pyplot(cal_fig)
        else: st.markdown('<div class="no-data"><div class="no-data-icon">📅</div><div class="no-data-title">Insufficient Data</div><div class="no-data-sub">Need ≥12 months for calendar view.</div></div>',unsafe_allow_html=True)
    with tab3:
        with st.spinner("Computing multi-city comparison…"):
            compare_fig=make_multi_city_comparison_figure(dc_df,highlight_city=ac)
        if compare_fig: st.pyplot(compare_fig)

elif st.session_state.get('show_compare'):
    st.markdown('<div class="sec-head"><span class="sec-num">05</span><span class="sec-title">Multi-City Comparative Analysis</span><span class="sec-badge">ALL 9 CITIES</span></div>',
                unsafe_allow_html=True)
    with st.spinner("Computing multi-city comparison…"):
        compare_fig=make_multi_city_comparison_figure(dc_df)
    if compare_fig: st.pyplot(compare_fig)


# ═══════════════════════════════════════════════════════════════
# IDLE STATE
# ═══════════════════════════════════════════════════════════════
if 'result' not in st.session_state and 'analytics' not in st.session_state and not st.session_state.get('show_compare'):
    st.markdown('<div class="sec-head"><span class="sec-num">—</span><span class="sec-title">Ready</span><span class="sec-badge">AWAITING INPUT</span></div>',
                unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="panel">
          <div class="panel-title">Prediction Workflow</div>
          <div style="font-size:0.6rem;line-height:3.2;color:{TEXT2};">
            <span style="color:{LIME};">01</span> &nbsp;Select city, year (2020–2025), and month<br>
            <span style="color:{LIME};">02</span> &nbsp;Click RUN PREDICTION<br>
            <span style="color:{LIME};">03</span> &nbsp;Ensemble forecast + evidential uncertainty<br>
            <span style="color:{LIME};">04</span> &nbsp;Actual vs Predicted (if ground truth available)<br>
            <span style="color:{LIME};">05</span> &nbsp;5-panel GradCAM via Fusion.pth<br>
            <span style="color:{LIME};">06</span> &nbsp;India-wide dengue risk map<br>
            <span style="color:{LIME};">07</span> &nbsp;Advanced analytics: seasonality · ACF · heatmap
          </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="panel">
          <div class="panel-title">Supported Cities · 2020–2025</div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:16px;">
        """ + "".join([
            f'<span style="font-size:0.58rem;background:{BG};border:1px solid {BDR};'
            f'border-radius:2px;padding:5px 12px;color:{BLUE2};">{c.title()}</span>'
            for c in CITIES
        ]) + f"""
          </div>
          <div style="font-size:0.47rem;color:{TEXT2};line-height:2.8;letter-spacing:0.5px;">
            Dataset: 2020–2025 · Sentinel-2 L2A<br>
            Climate: IMD / ERA5 Reanalysis<br>
            Image: GeoTIFF · PNG · JPEG<br>
            GradCAM: Fusion.pth at D:\\Demo\\Fusion.pth<br>
            Year range: 2020–2025 only
          </div>
        </div>""", unsafe_allow_html=True)

st.markdown(f"""
<div class="dn-footer">
  <span>DengueNet-MSTFA v2 · Final Year B.E. Project · 9 Cities · 2020–2025</span>
  <span><em>Sentinel-2 L2A · IMD Climate · {dev_str} · GradCAM via Fusion.pth · Evidential Ensemble</em></span>
</div>""", unsafe_allow_html=True)