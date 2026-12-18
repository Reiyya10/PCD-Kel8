"""Membuat 150 titik proxy dan template acak independen (tanpa mengarang ground truth)."""
import argparse
from pathlib import Path
import numpy as np
from analisis_lengkap import DATES,locate,to_db,make_samples,write_csv,polygon_mask,EVENT
from analysis_extensions import independent_template
from grid import points_geojson

def buat(data_dir,out,aoi=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw={k:to_db(np.load(locate(data_dir,k),allow_pickle=False)) for k,_ in DATES}
    valid=np.logical_and.reduce([np.isfinite(x) for x in raw.values()])
    if aoi:valid &= polygon_mask(aoi,valid.shape)
    if not valid.any():raise ValueError("Tidak ada piksel valid bersama di AOI")
    samples=make_samples(raw,valid);independent=independent_template(valid)
    fields=["id_titik","baris_y","kolom_x","db_sebelum","db_banjir","selisih_db",
            "label_proxy","label_verifikasi","sumber_referensi"]
    write_csv(out/"titik_validasi.csv",samples,fields)
    write_csv(out/"titik_validasi_independen_template.csv",independent,list(independent[0]))
    if samples:points_geojson(out/"titik_proxy.geojson",samples,valid.shape)
    points_geojson(out/"titik_independen.geojson",independent,valid.shape)
    fig,ax=plt.subplots(figsize=(7,7));ax.imshow(np.where(valid,raw[EVENT],np.nan),cmap="gray",vmin=-25,vmax=0)
    for lab,color,title in [(1,"cyan","Kandidat genangan"),(0,"yellow","Kandidat bukan genangan")]:
        pts=[r for r in samples if r["label_proxy"]==lab]
        ax.scatter([r["kolom_x"] for r in pts],[r["baris_y"] for r in pts],s=14,c=color,label=f"{title} ({len(pts)})")
    ax.set_title(f"{len(samples)} titik proxy — belum validasi independen");ax.axis("off");ax.legend(loc="lower left")
    fig.tight_layout();fig.savefig(out/"sebaran_titik_validasi.png",dpi=160);plt.close(fig)
    print(f"{len(samples)} titik proxy dan {len(independent)} titik acak independen (label kosong) tersedia di {out}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,default=Path("."))
    p.add_argument("--aoi",type=Path)
    a=p.parse_args();buat(a.data_dir,a.output,a.aoi)
