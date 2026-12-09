import numpy as np
from PIL import Image
from skimage import color, transform
from grain_size import boundary_map, remove_twin_traces, linear_intercept, planimetric
Image.MAX_IMAGE_PIXELS=None
TARGET=2.2124   # coarsest native scale in the set; only ever downsample
cal=[("1200_100x.tiff",2.2124),("1200_155X DIC.tiff",1.4760),("1200_200x.tiff",1.0989),
     ("1200_476X.tiff",0.4785),("1200_476x_DIC.tiff",0.4785),
     ("950_100X.tiff",2.2124),("950_100X2.tiff",2.2124),("950_400X.tiff",0.5495)]
res={}
for f,upx in cal:
    g=color.rgb2gray(np.asarray(Image.open(f"Stainless steel/HT/Optical/{f}").convert("RGB"))[:-60])
    g=transform.rescale(g,upx/TARGET,anti_aliasing=True)
    bnd,_=remove_twin_traces(boundary_map(g))
    i=linear_intercept(bnd,TARGET); p,_=planimetric(bnd,TARGET)
    if not i or not p: print(f"{f}: insufficient"); continue
    cond="1200 C" if f.startswith("1200") else "950 C"
    res.setdefault(cond,[]).append((f,i,p))
    print(f"{f:20s} l={i['l_bar_um']:5.1f}um G={i['ASTM_G']:4.1f} | ECD={p['ECD_mean_um']:5.1f}um G={p['ASTM_G']:4.1f} n={p['n_grains']:5d}",flush=True)
print()
for c,rows in res.items():
    L=np.array([r[1]['ASTM_G'] for r in rows]); E=np.array([r[2]['ASTM_G'] for r in rows])
    lb=np.array([r[1]['l_bar_um'] for r in rows]); ec=np.array([r[2]['ECD_mean_um'] for r in rows])
    print(f"{c}  ({len(rows)} fields)")
    print(f"   E112 intercept : l_bar = {lb.mean():5.1f} +- {lb.std(ddof=1):4.1f} um   ASTM G = {L.mean():.1f} +- {L.std(ddof=1):.1f}")
    print(f"   planimetric    : ECD   = {ec.mean():5.1f} +- {ec.std(ddof=1):4.1f} um   ASTM G = {E.mean():.1f} +- {E.std(ddof=1):.1f}")
