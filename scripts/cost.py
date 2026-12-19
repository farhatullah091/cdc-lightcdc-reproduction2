"""Parameter counts and compute (GMACs) for every model in Table 2; writes results/cost.csv.
Usage: python scripts/cost.py"""
# Parameter counts and FLOPs at 3x256x256 for the exact Section 9 / LightCDC model definitions (weights=None: counts do not depend on weights)
import torch, torch.nn as nn, time
from torchvision.models import shufflenet_v2_x0_5, mobilenet_v2, efficientnet_b0, googlenet
from torch.utils.flop_counter import FlopCounterMode
def lightcdc():
    m=shufflenet_v2_x0_5(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.fc=nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Dropout(0.5),nn.Linear(512,512),nn.ReLU(),nn.BatchNorm1d(512),nn.Linear(512,2)); return m
def shuf():
    m=shufflenet_v2_x0_5(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.fc=nn.Linear(1024,2); return m
def mnv2():
    m=mobilenet_v2(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.classifier[1]=nn.Linear(m.classifier[1].in_features,2); return m
def effb0():
    m=efficientnet_b0(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.classifier[1]=nn.Linear(m.classifier[1].in_features,2); return m
def gnet():
    m=googlenet(weights=None,aux_logits=True,init_weights=False); m.aux1=None; m.aux2=None; m.aux_logits=False
    for p in m.parameters(): p.requires_grad=False
    m.fc=nn.Linear(m.fc.in_features,2); return m
import os, csv
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
x=torch.zeros(1,3,256,256); rows=[]
for name,f in [("LightCDC (frozen)",lightcdc),("ShuffleNetV2-0.5 + linear",shuf),("MobileNetV2 + linear",mnv2),("EfficientNet-B0 + linear",effb0),("GoogLeNet + linear",gnet)]:
    m=f().eval()
    tot=sum(p.numel() for p in m.parameters()); tr=sum(p.numel() for p in m.parameters() if p.requires_grad)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad(): m(x)
    print(f"{name:18s} total {tot:>10,d}  trainable {tr:>8,d}  GFLOPs@256 {fc.get_total_flops()/1e9:.3f} (GMACs {fc.get_total_flops()/2e9:.3f})")
    rows.append([name,tot,tr,round(fc.get_total_flops()/2e9,4)])
rows.append(["LightCDC (scratch)",rows[0][1],rows[0][1],rows[0][3]])
with open(os.path.join(ROOT,"results","cost.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["model","params_total","params_trainable","gmacs_256"]); w.writerows(rows)
print("wrote results/cost.csv")
