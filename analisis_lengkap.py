"""Pipeline lengkap PCD Kelompok 8. Jalankan dengan Python 3.10+."""
from __future__ import annotations

import argparse
import csv
import json
import math
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from grid import BBOX_WGS84, projected_bounds, transform_xy, points_geojson
from analysis_extensions import (METRIC_FIELDS, independent_template, agreement, sensitivity,
    reference_mask_metrics, export_geotiff, write_report)

DATES = [
    ("kering_20260808", "Kering 8 Agu"),
    ("kering_20260820", "Kering 20 Agu"),
    ("kering_20260901", "Kering 1 Sep"),
    ("kering_20260913", "Kering 13 Sep"),
    ("sebelum_20261025", "Sebelum 25 Okt"),
    ("banjir_20261031", "Pengamatan 31 Okt"),
    ("surut_20261106", "Pasca 6 Nov"),
]
EVENT = "banjir_20261031"
RES_M = 10.0
DELTA_DB = -3.0
MIN_PIXELS = 20
METHODS = ("Backscatter Difference", "Otsu air baru")


def to_db(arr):
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError("Array harus berbentuk (tinggi, lebar, 2): VV dan dataMask")
    vv = arr[..., 0]
    valid = (arr[..., 1] > 0) & np.isfinite(vv) & (vv >= 0)
    return np.where(valid, 10 * np.log10(np.clip(vv, 1e-6, None)), np.nan)


def smooth(x, size=5):
    if size<1 or size%2==0:
        raise ValueError("Ukuran median harus ganjil positif")
    valid = np.isfinite(x)
    if not np.any(valid):
        raise ValueError("Citra tidak memiliki piksel valid")
    y = ndi.median_filter(np.where(valid, x, np.nanmedian(x)), size=size)
    return np.where(valid, y, np.nan)


def otsu_threshold(values, bins=256):
    """Ambang Otsu: maksimum variansi antara dua kelas histogram."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size < 2 or values.min() == values.max():
        raise ValueError("Otsu memerlukan minimal dua nilai intensitas berbeda")
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(hist, dtype=float)
    weighted = np.cumsum(hist * centers, dtype=float)
    total = weight[-1]
    valid = (weight[:-1] > 0) & (weight[:-1] < total)
    variance = np.full(bins - 1, -np.inf)
    w0 = weight[:-1][valid]
    w1 = total - w0
    mean0 = weighted[:-1][valid] / w0
    mean1 = (weighted[-1] - weighted[:-1][valid]) / w1
    variance[valid] = w0 * w1 * (mean0 - mean1) ** 2
    return float(edges[int(np.argmax(variance)) + 1])


def clean(mask, min_pixels=MIN_PIXELS):
    """Penghapusan komponen kecil: 4-konektivitas; label akhir: 8-konektivitas."""
    lab, _ = ndi.label(mask, structure=ndi.generate_binary_structure(2, 1))
    keep = np.bincount(lab.ravel()) >= min_pixels
    keep[0] = False
    cleaned = keep[lab]
    components, count = ndi.label(cleaned, structure=ndi.generate_binary_structure(2, 2))
    return cleaned, components, int(count)


def polygon_mask(path, shape):
    """Rasterisasi GeoJSON WGS84 ke grid UTM 47N sesuai BBox pada skrip asli.
    Membutuhkan pyproj atau PROJ sistem. Tidak mengklaim poligon jika file tidak ada.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    x0,y0,x1,y1=projected_bounds()
    h, w = shape
    # Rasterisasi pada koordinat pusat piksel: uji pusat piksel terhadap poligon.
    # matplotlib.path menyediakan point-in-polygon untuk eksterior dan lubang.
    from matplotlib.path import Path as MplPath
    cols, rows = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    pts = np.column_stack((x0 + cols.ravel() * (x1-x0)/w,
                           y1 - rows.ravel() * (y1-y0)/h))
    del cols, rows
    def geometries(g):
        typ = g.get("type")
        if typ == "FeatureCollection":
            for f in g["features"]:
                yield from geometries(f)
        elif typ == "Feature":
            if g.get("geometry"):
                yield from geometries(g["geometry"])
        elif typ == "GeometryCollection":
            for sub in g["geometries"]:
                yield from geometries(sub)
        elif typ == "Polygon":
            yield g["coordinates"]
        elif typ == "MultiPolygon":
            yield from g["coordinates"]
        else:
            raise ValueError(f"Tipe geometri tidak didukung: {typ}")
    def ring_inside(ring):
        xy = np.asarray(ring, dtype=float)
        if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] < 4 or not np.array_equal(xy[0,:2], xy[-1,:2]):
            raise ValueError("Ring poligon tidak valid")
        x, y = transform_xy(xy[:,0], xy[:,1])
        return MplPath(np.column_stack((x,y)), closed=True).contains_points(pts)
    mask = np.zeros(h*w, dtype=bool)
    for polygon in geometries(doc):
        interior = ring_inside(polygon[0])
        for hole in polygon[1:]:
            interior &= ~ring_inside(hole)
        mask |= interior
    if not mask.any():
        raise ValueError("Poligon AOI tidak beririsan dengan bingkai citra; periksa CRS/koordinat")
    return mask.reshape(shape)


def locate(root, name):
    for path in (root / f"{name}.npy", root / "data" / f"{name}.npy"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Data tidak ditemukan: {name}.npy (di {root} atau {root/'data'})")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def glcm_features(values, mask, levels=16):
    """GLCM simetris; intensitas dB -25..0, tetangga 1 piksel horizontal/vertikal
    yang keduanya berada dalam objek. Fitur agregat dari matriks gabungan.
    """
    q = np.floor((np.clip(np.where(np.isfinite(values),values,-25),-25,0)+25)/25*levels)
    q = np.minimum(q, levels-1).astype(int)
    mat = np.zeros((levels,levels), dtype=float)
    for a,b,valid in [
        (q[:,:-1],q[:,1:],mask[:,:-1]&mask[:,1:]),
        (q[:-1,:],q[1:,:],mask[:-1,:]&mask[1:,:]),
    ]:
        np.add.at(mat,(a[valid], b[valid]),1)
        np.add.at(mat,(b[valid], a[valid]),1)
    if mat.sum() == 0:
        return {"glcm_contrast": None, "glcm_homogeneity": None, "glcm_energy": None}
    p = mat/mat.sum()
    i,j=np.indices(p.shape)
    return {"glcm_contrast": float(np.sum(p*(i-j)**2)),
            "glcm_homogeneity": float(np.sum(p/(1+(i-j)**2))),
            "glcm_energy": float(np.sqrt(np.sum(p*p)))}


def extract_features(lab, intensity, scene, method):
    for index, region in enumerate(ndi.find_objects(lab),1):
        if region is None:
            continue
        m = lab[region] == index
        coords=np.column_stack(np.nonzero(m))
        n=len(coords)
        perimeter=(np.count_nonzero(np.diff(np.pad(m,1).astype(np.int8),axis=0))+
                   np.count_nonzero(np.diff(np.pad(m,1).astype(np.int8),axis=1)))*RES_M
        area=n*RES_M**2
        if n>1:
            eig=np.maximum(np.linalg.eigvalsh(np.cov(coords, rowvar=False, bias=True)),0)
            ecc=float(np.sqrt(max(0,1-eig[0]/eig[1]))) if eig[1]>0 else 0.
        else:
            ecc=0.
        patch=intensity[region]
        vals=patch[m]
        yield {"scene":scene,"metode":method,"id_objek":index,"jumlah_piksel":n,
               "luas_m2":area,"luas_ha":area/10000,
               "keliling_grid_m":float(perimeter),
               "kekompakan":4*math.pi*area/perimeter**2,
               "eksentrisitas":ecc,"rerata_db":float(vals.mean()),
               "std_db":float(vals.std()),**glcm_features(patch,m)}


def make_samples(raw, valid):
    """Mengikuti kriteria kandidat otomatis skrip repo; bukan ground truth."""
    before=raw["sebelum_20261025"]
    event=raw[EVENT]
    dry=raw["kering_20260913"]
    delta=event-before
    pos=np.argwhere(valid&(event < -14)&(delta < -3)&(dry>-14))
    neg=np.argwhere(valid&(delta>-1.5))
    rng=np.random.RandomState(42)
    rows=[]
    for prefix,label,pts in (("B",1,pos),("NB",0,neg)):
        pts=pts[rng.choice(len(pts),min(75,len(pts)),replace=False)]
        for i,(r,c) in enumerate(pts,1):
            rows.append({"id_titik":f"{prefix}_{i:02d}","baris_y":int(r),
                         "kolom_x":int(c),"db_sebelum":round(float(before[r,c]),2),
                         "db_banjir":round(float(event[r,c]),2),
                         "selisih_db":round(float(delta[r,c]),2),
                         "label_proxy":label,"label_verifikasi":"","sumber_referensi":""})
    return rows


def evaluate(rows, masks, label_key, valid, reference_required=False):
    """Evaluasi titik sampel; abaikan baris tanpa label, tolak koordinat tidak valid."""
    accepted=[]
    for r in rows:
        val=str(r.get(label_key,"")).strip()
        if val=="":
            continue
        if val not in ("0","1"):
            raise ValueError(f"Label {label_key} harus 0, 1, atau kosong")
        if reference_required and not str(r.get("sumber_referensi","")).strip():
            raise ValueError("Label manual harus menyertakan sumber_referensi")
        y,x=int(r["baris_y"]),int(r["kolom_x"])
        if not(0<=y<valid.shape[0] and 0<=x<valid.shape[1] and valid[y,x]):
            raise ValueError(f"Titik di luar area valid: {y}, {x}")
        accepted.append((y,x,int(val)))
    if len({(r,c) for r,c,_ in accepted}) !=len(accepted):
        raise ValueError("Titik evaluasi duplikat")
    if not accepted:
        return []
    def div(a,b):
        return a/b if b else None
    result=[]
    for method in METHODS:
        mask=masks[(EVENT,method)]
        y_true=np.array([v for _,_,v in accepted],dtype=bool)
        y_pred=np.array([mask[y,x] for y,x,_ in accepted],dtype=bool)
        tp=int((y_true&y_pred).sum()); tn=int((~y_true&~y_pred).sum())
        fp=int((~y_true&y_pred).sum()); fn=int((y_true&~y_pred).sum())
        result.append({"metode":method,"jenis_label":label_key,"n":len(y_true),
                       "TP":tp,"TN":tn,"FP":fp,"FN":fn,
                       "IoU":div(tp,tp+fp+fn),"precision":div(tp,tp+fp),
                       "recall":div(tp,tp+fn),"accuracy":div(tp+tn,len(y_true)),
                       "F1":div(2*tp,2*tp+fp+fn)})
    return result


def visualise(raw, masks, summaries, samples, out, scope, area, db, ref, shared, sens):
    raw = {k: np.where(area, v, np.nan) for k,v in raw.items()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=[DATES[i] for i in [3,4,5,6]]
    fig,axs=plt.subplots(1,4,figsize=(14,4.1))
    fig.subplots_adjust(left=.035,right=.88,top=.79,bottom=.15,wspace=.15)
    for ax,(k,title) in zip(axs,selected):
        im=ax.imshow(raw[k],cmap="gray",vmin=-25,vmax=0)
        ax.set_title(title); ax.axis("off")
    fig.colorbar(im,cax=fig.add_axes([.91,.16,.014,.61]),label="VV (dB)")
    fig.suptitle("Citra Sentinel-1 multitemporal | Deli Tua")
    fig.text(.02,.02,"Contains modified Copernicus Sentinel data 2026",fontsize=9)
    fig.savefig(out/"citra_multitemporal.png",dpi=160); plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(13,8.7))
    fig.subplots_adjust(left=.03,right=.97,top=.86,bottom=.07,hspace=.34,wspace=.08)
    for i,method in enumerate(METHODS):
        for j,(k,title) in enumerate(DATES[4:]):
            ax=axs[i,j]; ax.imshow(raw[k],cmap="gray",vmin=-25,vmax=0)
            mask=masks[(k,method)]
            overlay=np.zeros((*mask.shape,4),dtype=np.float32); overlay[mask]=[0,.9,1,.9]
            ax.imshow(overlay); ax.set_title(f"{method}\n{title} | {mask.sum()*.01:.2f} ha",fontsize=10)
            ax.axis("off")
    fig.suptitle("Kandidat genangan (sian) — bukan genangan terkonfirmasi")
    fig.text(.02,.02,f"{scope} | Contains modified Copernicus Sentinel data 2026",fontsize=9)
    fig.savefig(out/"perbandingan_segmentasi.png",dpi=170); plt.close(fig)

    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(DATES))
    for method,color,off in zip(METHODS,["#247A74","#E69B45"],[-.19,.19]):
        vals=[next(r["luas_ha"] for r in summaries if r["scene"]==k and r["metode"]==method) for k,_ in DATES]
        ax.bar(x+off,vals,.36,label=method,color=color)
    ax.set_xticks(x,[t for _,t in DATES],rotation=25,ha="right")
    ax.set_ylabel("Luas kandidat (ha)");ax.legend();ax.grid(axis="y",alpha=.25)
    ax.set_title("Perbandingan luas kandidat genangan | "+scope)
    fig.tight_layout();fig.savefig(out/"grafik_luas.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,7));ax.imshow(raw[EVENT],cmap="gray",vmin=-25,vmax=0)
    for val,col,lab in [(1,"cyan","Kandidat genangan"),(0,"yellow","Kandidat bukan genangan")]:
        pts=[p for p in samples if p["label_proxy"]==val]
        ax.scatter([p["kolom_x"] for p in pts],[p["baris_y"] for p in pts],s=12,c=col,label=lab)
    ax.set_title(f"{len(samples)} titik proxy — belum validasi independen");ax.axis("off");ax.legend(loc="lower left")
    fig.tight_layout();fig.savefig(out/"titik_validasi_proxy.png",dpi=170);plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(13,5))
    fig.subplots_adjust(left=.035,right=.89,top=.82,bottom=.15,wspace=.12)
    for ax,(k,title) in zip(axs,DATES[4:]):
        im=ax.imshow(np.where(shared,db[k]-ref,np.nan),cmap="RdBu_r",vmin=-6,vmax=6)
        ax.set_title(title);ax.axis("off")
    fig.colorbar(im,cax=fig.add_axes([.92,.18,.015,.55]),label="Perubahan VV (dB)")
    fig.suptitle("Selisih backscatter terhadap median empat citra kering")
    fig.text(.025,.05,"Biru = penurunan dB | Contains modified Copernicus Sentinel data 2026",fontsize=9)
    fig.savefig(out/"peta_selisih_db.png",dpi=170);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=False)
    for ax,method in zip(axs,METHODS):
        group=[r for r in sens if r["metode"]==method]
        for threshold in sorted({r["threshold_db"] for r in group}):
            rows=sorted([r for r in group if r["threshold_db"]==threshold],key=lambda r:r["min_piksel"])
            ax.plot([r["min_piksel"] for r in rows],[r["luas_ha"] for r in rows],marker="o",label=f"{threshold:.2f} dB")
        ax.set(title=method,xlabel="Ukuran minimum objek (piksel)",ylabel="Luas kandidat (ha)")
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.suptitle("Sensitivitas parameter | 31 Oktober (bukan evaluasi akurasi)")
    fig.tight_layout();fig.savefig(out/"grafik_sensitivitas.png",dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5))
    for k,title in DATES:
        z=raw[k][np.isfinite(raw[k])]
        ax.hist(z,bins=np.linspace(-35,10,100),density=True,histtype="step",label=title)
    ax.set(xlabel="VV (dB)",ylabel="Densitas",title="Distribusi backscatter sebelum filter median")
    ax.legend(fontsize=8,ncol=2); fig.tight_layout();fig.savefig(out/"histogram_backscatter.png",dpi=170);plt.close(fig)


def run(data_dir, out, aoi=None, manual=None, delta=DELTA_DB, min_pixels=MIN_PIXELS,
        median_size=5, reference_mask=None, reference_source=None):
    if not np.isfinite(delta) or delta>=0: raise ValueError("Threshold difference harus negatif")
    if min_pixels<1: raise ValueError("Ukuran minimum objek harus positif")
    data_dir=Path(data_dir); out=Path(out);out.mkdir(parents=True,exist_ok=True)
    paths={k:locate(data_dir,k) for k,_ in DATES}
    arr={k:np.load(p,allow_pickle=False) for k,p in paths.items()}
    raw={k:to_db(a) for k,a in arr.items()}
    shape=raw[EVENT].shape
    if any(a.shape!=shape for a in raw.values()):
        raise ValueError("Dimensi citra berbeda: perlu registrasi/regrid sebelum analisis")
    # Jika poligon asli tersedia, gunakan otomatis; bila tidak, ruang lingkup hanya BBox.
    if aoi is None:
        aoi=next((p for p in (data_dir/"aoi_delitua.geojson",data_dir/"data"/"aoi_delitua.geojson")
                  if p.is_file()),None)
    area=polygon_mask(aoi,shape) if aoi else np.ones(shape,dtype=bool)
    scope="AOI poligon" if aoi else "Bingkai BBox (belum poligon administratif)"
    shared=area & np.logical_and.reduce([np.isfinite(x) for x in raw.values()])
    if not shared.any():
        raise ValueError("Tidak ada piksel valid bersama antar waktu")
    db={k:smooth(v,median_size) for k,v in raw.items()}
    ref=np.nanmedian(np.stack([v for k,v in db.items() if k.startswith("kering")]),axis=0)
    threshold=otsu_threshold(db[EVENT][shared])
    summaries=[];features=[];stats=[];masks={}
    for k,_ in DATES:
        z=raw[k][shared]
        stats.append({"scene":k,"baris":shape[0],"kolom":shape[1],"piksel_aoi":int(area.sum()),
                      "piksel_valid_bersama":int(shared.sum()),
                      "nodata_dataMask_pct":float((arr[k][...,1][area]<=0).mean()*100),
                      "min_db":float(z.min()),"max_db":float(z.max()),"mean_db":float(z.mean()),
                      "p05_db":float(np.percentile(z,5)),"p50_db":float(np.percentile(z,50)),
                      "p95_db":float(np.percentile(z,95))})
        tests=[(db[k]-ref<delta)&shared,
               (db[k]<threshold)&(ref>=threshold)&shared]
        for method,candidate in zip(METHODS,tests):
            mask,lab,count=clean(candidate,min_pixels);masks[(k,method)]=mask
            n=int(mask.sum()); ha=n*RES_M**2/10000
            summaries.append({"scene":k,"metode":method,"piksel_sebelum_filter":int(candidate.sum()),
                              "piksel_kandidat":n,"luas_km2":ha/100,"luas_ha":ha,
                              "persen_area_valid":float(n/shared.sum()*100),"jumlah_objek":count})
            scene_features=list(extract_features(lab,db[k],k,method))
            summaries[-1]["keliling_total_grid_m"]=sum(f["keliling_grid_m"] for f in scene_features)
            features.extend(scene_features)
    summary_lookup={(r["scene"],r["metode"]):r for r in summaries}
    order=[k for k,_ in DATES]
    for r in summaries:
        idx=order.index(r["scene"])
        prior=summary_lookup[(order[idx-1],r["metode"])] if idx else None
        r["perubahan_ha_vs_scene_sebelumnya"]=None if prior is None else r["luas_ha"]-prior["luas_ha"]
        r["perubahan_persen_vs_scene_sebelumnya"]=None if prior is None or prior["luas_ha"]==0 else (r["luas_ha"]/prior["luas_ha"]-1)*100
    samples=make_samples(raw,shared)
    proxy=evaluate(samples,masks,"label_proxy",shared)
    manual_results=[]
    if manual:
        with Path(manual).open(newline="",encoding="utf-8-sig") as f:
            manual_rows=list(csv.DictReader(f))
        manual_results=evaluate(manual_rows,masks,"label_verifikasi",shared,reference_required=True)
    write_csv(out/"statistik_citra.csv",stats,list(stats[0]))
    write_csv(out/"ringkasan_luas.csv",summaries,list(summaries[0]))
    feature_fields=["scene","metode","id_objek","jumlah_piksel","luas_m2","luas_ha",
                    "keliling_grid_m","kekompakan","eksentrisitas","rerata_db","std_db",
                    "glcm_contrast","glcm_homogeneity","glcm_energy"]
    write_csv(out/"fitur_objek.csv",features,feature_fields)
    aggs=[]
    fields=["luas_ha","keliling_grid_m","kekompakan","eksentrisitas","rerata_db",
            "std_db","glcm_contrast","glcm_homogeneity","glcm_energy"]
    for scene,_ in DATES:
        for method in METHODS:
            subset=[r for r in features if r["scene"]==scene and r["metode"]==method]
            row={"scene":scene,"metode":method,"n_objek":len(subset)}
            for f in fields:
                values=[r[f] for r in subset if r[f] is not None]
                row["mean_"+f]=float(np.mean(values)) if values else None
            row["maks_luas_ha"]=max((r["luas_ha"] for r in subset),default=None)
            aggs.append(row)
    write_csv(out/"ringkasan_fitur.csv",aggs,list(aggs[0]))
    sample_fields=["id_titik","baris_y","kolom_x","db_sebelum","db_banjir","selisih_db","label_proxy","label_verifikasi","sumber_referensi"]
    write_csv(out/"titik_validasi_manual_template.csv",samples,sample_fields)
    independent=independent_template(shared)
    write_csv(out/"titik_validasi_independen_template.csv",independent,list(independent[0]))
    # Simpan titik ke GeoJSON agar bisa ditinjau di QGIS; koordinat rekonstruksi.
    if samples: points_geojson(out/"titik_proxy.geojson",samples,shape)
    points_geojson(out/"titik_independen.geojson",independent,shape)
    write_csv(out/"evaluasi_proxy.csv",proxy,METRIC_FIELDS)
    write_csv(out/"evaluasi_manual.csv",manual_results,METRIC_FIELDS)
    ref_metrics=reference_mask_metrics(reference_mask,reference_source,shared,masks,EVENT,METHODS) if reference_mask else []
    write_csv(out/"evaluasi_mask_referensi.csv",ref_metrics,METRIC_FIELDS)
    agreements=agreement(masks,DATES,METHODS,RES_M)
    write_csv(out/"kesepakatan_metode.csv",agreements,list(agreements[0]))
    sens=sensitivity(db,ref,shared,EVENT,threshold,clean,delta,min_pixels,RES_M)
    write_csv(out/"sensitivitas_parameter.csv",sens,list(sens[0]))
    geodir=out/"geotiff";geodir.mkdir(exist_ok=True)
    for k,_ in DATES:
        for i,m in enumerate(METHODS):
            export_geotiff(geodir/f"{k}_{'difference' if i==0 else 'otsu'}.tif",masks[(k,m)],shared)
    periods={f"{k}_{i}":masks[(k,m)] for k,_ in DATES for i,m in enumerate(METHODS)}
    np.savez_compressed(out/"mask_segmentasi.npz",**periods)
    np.save(out/"mask_area_valid.npy",shared)
    np.save(out/"komposit_kering_db.npy",ref)
    metadata={"area_kajian":scope,"geojson":str(Path(aoi).name) if aoi else None,
              "bbox_epsg4326":BBOX_WGS84,"proyeksi_grid":"EPSG:32647",
              "dimensi_grid":list(shape),"resolusi_grid_nominal_m":RES_M,
              "luas_bingkai_nominal_ha":shape[0]*shape[1]*RES_M**2/10000,
              "piksel_valid_bersama":int(shared.sum()),"ambang_difference_db":delta,
              "ambang_otsu_db":threshold,"min_piksel_objek":min_pixels,"median_filter":median_size,
              "bbox_utm_rekonstruksi":projected_bounds(),
              "georeferensi":"Rekonstruksi BBox asli; belum diverifikasi terhadap GeoTIFF produk asli",
              "sumber_data":[{"scene":k,"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in paths.items()],
              "sumber_mask_referensi":reference_source if reference_mask else None,
              "metode_otsu":"Ambang dari citra 31 Oktober dipakai untuk seluruh fase; air saat pengamatan yang bukan air pada referensi kering.",
              "validasi":"Proxy berdasarkan backscatter; bukan ground truth atau akurasi banjir nyata.",
              "n_label_manual":manual_results[0]["n"] if manual_results else 0,
              "catatan":"Tanggal 31 Oktober adalah pengamatan setelah rentang puncak 27–30 Oktober di proposal. Metadata akuisisi asli perlu diverifikasi."}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    visualise(raw,masks,summaries,samples,out,scope,area,db,ref,shared,sens)
    write_report(out,metadata,summaries,agreements,proxy,manual_results,ref_metrics,METHODS,EVENT)
    print(json.dumps(metadata,indent=2,ensure_ascii=False))
    for r in summaries:
        print(f"{r['scene']:20s} {r['metode']:24s} {r['luas_ha']:8.2f} ha | {r['jumlah_objek']:4d} objek")
    print("Hasil evaluasi proxy (BUKAN akurasi independen):",proxy)
    print(f"Tersimpan di {out}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("hasil_analisis"))
    parser.add_argument("--aoi",type=Path,help="GeoJSON poligon WGS84 asli (opsional)")
    parser.add_argument("--manual",type=Path,help="CSV berlabel manual dan sumber referensi (opsional)")
    parser.add_argument("--delta",type=float,default=DELTA_DB,help="Threshold Difference (dB)")
    parser.add_argument("--min-pixels",type=int,default=MIN_PIXELS,help="Ukuran minimum objek")
    parser.add_argument("--median-size",type=int,default=5,help="Ukuran median filter ganjil")
    parser.add_argument("--reference-mask",type=Path,help="Mask NPY independen 0/1/255 pada grid sama")
    parser.add_argument("--reference-source",help="Sumber dan tanggal mask referensi")
    args=parser.parse_args()
    run(args.data_dir,args.output,args.aoi,args.manual,args.delta,args.min_pixels,args.median_size,
        args.reference_mask,args.reference_source)

if __name__=="__main__":
    main()
