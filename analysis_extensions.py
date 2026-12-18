"""Keluaran tambahan: konsistensi metode, sensitivitas, titik referensi, GeoTIFF, dan ringkasan."""
import csv
import json
from pathlib import Path
import numpy as np
from grid import projected_bounds, points_geojson

METRIC_FIELDS=["metode","jenis_label","n","TP","TN","FP","FN","IoU","precision","recall","accuracy","F1"]

def save_csv(path, rows, fields=None):
    if fields is None: fields=list(rows[0])
    with Path(path).open("w", newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def metric(true,pred, method, jenis):
    true=np.asarray(true,dtype=bool);pred=np.asarray(pred,dtype=bool)
    def div(x,y):return x/y if y else None
    tp=int((true&pred).sum());tn=int((~true&~pred).sum());fp=int((~true&pred).sum());fn=int((true&~pred).sum())
    return dict(metode=method,jenis_label=jenis,n=int(true.size),TP=tp,TN=tn,FP=fp,FN=fn,
                IoU=div(tp,tp+fp+fn),precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                accuracy=div(tp+tn,true.size),F1=div(2*tp,2*tp+fp+fn))

def independent_template(valid, n=150, seed=2026):
    """Sampel acak seragam dari AOI; model/prediksi tidak menentukan label.
    Label dan sumber wajib diisi melalui data independen sebelum evaluasi.
    """
    pts=np.argwhere(valid);rng=np.random.default_rng(seed)
    sel=pts[rng.choice(len(pts),min(n,len(pts)),replace=False)]
    return [dict(id_titik=f"R_{i+1:03d}",baris_y=int(y),kolom_x=int(x),
                 label_verifikasi="",sumber_referensi="") for i,(y,x) in enumerate(sel)]

def agreement(masks, dates, methods, res=10.):
    ret=[]
    for scene,_ in dates:
        a,b=[masks[(scene,m)] for m in methods]
        inter=int((a&b).sum());union=int((a|b).sum())
        ret.append(dict(scene=scene,difference_saja=int((a&~b).sum()),otsu_saja=int((b&~a).sum()),
                        irisan_piksel=inter,gabungan_piksel=union,irisan_ha=inter*res**2/10000,
                        IoU_antarmetode=inter/union if union else None))
    return ret

def sensitivity(db,ref,shared,event,threshold,clean,delta,min_pixels,res):
    """Uji robustness pada satu citra utama; bukan pemilihan parameter dari ground truth."""
    rows=[]
    for meth,thresholds in (("Backscatter Difference",sorted({-2.,-3.,-4.,delta})),
                            ("Otsu air baru",sorted({threshold-1.,threshold,threshold+1.}))):
        for t in thresholds:
            candidate=((db[event]-ref<t) if meth.startswith("Backscatter") else
                       ((db[event]<t)&(ref>=t)))&shared
            for size in sorted({1,10,20,50,min_pixels}):
                m,_,n=clean(candidate,size)
                rows.append(dict(scene=event,metode=meth,threshold_db=float(t),
                                 min_piksel=size,piksel_kandidat=int(m.sum()),
                                 luas_ha=float(m.sum()*res**2/10000),jumlah_objek=n,
                                 konfigurasi_utama=bool(size==min_pixels and
                                     np.isclose(t,delta if meth.startswith("Backscatter") else threshold))))
    return rows

def reference_mask_metrics(path,source,shared,masks,event,methods):
    if not source or not source.strip():
        raise ValueError("--reference-source wajib diisi untuk --reference-mask")
    a=np.load(path,allow_pickle=False)
    if a.shape!=shared.shape or not np.isin(a,[0,1,255]).all():
        raise ValueError("Mask referensi harus NPY grid yang sama, berisi 0, 1, atau 255 (tidak diketahui)")
    valid=shared&(a!=255)
    if not valid.any():raise ValueError("Mask referensi tidak memiliki label valid dalam AOI")
    return [metric(a[valid]==1,masks[(event,m)][valid],m,"mask_referensi_independen") for m in methods]

def export_geotiff(path,mask,valid):
    """GeoTIFF uint8 berlabel 0/1 dan nodata 255. Grid dari BBox rekonstruksi."""
    from PIL import Image,TiffImagePlugin
    h,w=mask.shape;xmin,ymin,xmax,ymax=projected_bounds()
    a=np.where(valid,mask.astype(np.uint8),255).astype(np.uint8)
    info=TiffImagePlugin.ImageFileDirectory_v2()
    info.tagtype[33550]=12;info[33550]=((xmax-xmin)/w,(ymax-ymin)/h,0.)
    info.tagtype[33922]=12;info[33922]=(0.,0.,0.,xmin,ymax,0.)
    info.tagtype[34735]=3
    info[34735]=(1,1,0,4,1024,0,1,1,1025,0,1,1,3072,0,1,32647,3076,0,1,9001)
    info.tagtype[42113]=2;info[42113]="255"
    info[270]="Kandidat genangan, grid rekonstruksi BBox; bukan genangan terverifikasi"
    Image.fromarray(a).save(path,tiffinfo=info,compression="tiff_lzw")

def write_report(out,mdata,summary,agreements,proxy,manual,ref_metrics,methods,event):
    def pct(x):return "—" if x is None else f"{100*x:.2f}%"
    lines=["# Ringkasan hasil analisis PCD Kelompok 8","",
           "**Bukan luas genangan banjir terkonfirmasi.**", "",
           f"- Ruang lingkup: {mdata['area_kajian']}",
           f"- Grid: {mdata['dimensi_grid'][0]} × {mdata['dimensi_grid'][1]}, nominal 10 m.",
           f"- Piksel valid bersama: {mdata['piksel_valid_bersama']:,}",
           f"- Ambang Difference: {mdata['ambang_difference_db']:.2f} dB; Otsu: {mdata['ambang_otsu_db']:.4f} dB.",
           f"- Ukuran minimum objek: {mdata['min_piksel_objek']} piksel.","",
           "## Luas kandidat", "",
           "| Fase | Metode | Luas ha | Jumlah objek |","|---|---|---:|---:|"]
    for r in summary:lines.append(f"| {r['scene']} | {r['metode']} | {r['luas_ha']:.2f} | {r['jumlah_objek']} |")
    lines += ["","## Evaluasi titik proxy (BUKAN akurasi independen)","",
              "| Metode | n | Accuracy | Precision | Recall | IoU | F1 |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in proxy:lines.append(f"| {r['metode']} | {r['n']} | {pct(r['accuracy'])} | {pct(r['precision'])} | {pct(r['recall'])} | {pct(r['IoU'])} | {pct(r['F1'])} |")
    ag=next(r for r in agreements if r["scene"]==event)
    lines += ["",f"IoU antara dua mask pada citra 31 Oktober: {pct(ag['IoU_antarmetode'])}. Ini hanya kesepakatan antarmetode.","",
              "## Validasi independen",
              f"- Titik manual: {manual[0]['n'] if manual else 0} label terisi.",
              f"- Mask referensi: {'tersedia untuk evaluasi' if ref_metrics else 'belum tersedia'}.",
              "- Tanpa referensi independen, ketepatan banjir aktual tidak dapat ditentukan.",
              "- BBox tidak sama dengan batas administratif. Metadata produk dan georeferensi asli perlu diverifikasi.",
              "- 31 Oktober berada setelah rentang puncak 27–30 Oktober pada proposal.","",
              "Contains modified Copernicus Sentinel data 2026."]
    (out/"ringkasan_hasil.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
