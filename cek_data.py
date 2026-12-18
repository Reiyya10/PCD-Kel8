"""Cek data dan visualisasi empat fase (versi lengkap dari skrip awal GitHub)."""
import argparse
from pathlib import Path
import numpy as np
from analisis_lengkap import DATES,locate,to_db

def cek(data_dir,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data={}
    for k,_ in DATES:
        a=np.load(locate(Path(data_dir),k),allow_pickle=False)
        z=to_db(a);v=np.isfinite(z)
        data[k]=z
        print(f"{k:20s} shape={a.shape} dtype={a.dtype} dataMask kosong={(a[...,1]<=0).mean()*100:.2f}% | median VV={np.median(z[v]):.2f} dB")
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,4,figsize=(14,4.1))
    fig.subplots_adjust(left=.035,right=.88,top=.79,bottom=.15,wspace=.15)
    for ax,(k,title) in zip(axes,DATES[3:]):
        im=ax.imshow(data[k],cmap="gray",vmin=-25,vmax=0);ax.set_title(title);ax.axis("off")
    fig.colorbar(im,cax=fig.add_axes([.91,.16,.014,.61]),label="VV (dB)")
    fig.suptitle("Dinamika multitemporal Deli Tua | Sentinel-1 GRD")
    fig.text(.02,.02,"Contains modified Copernicus Sentinel data 2026",fontsize=9)
    fig.savefig(out,dpi=160);plt.close(fig)
    print("Tersimpan:",out)
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,default=Path("gambar/gambar_2_1_dinamika_banjir.png"))
    a=p.parse_args();cek(a.data_dir,a.output)
