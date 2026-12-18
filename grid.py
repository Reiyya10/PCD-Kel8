"""Grid spasial rekonstruksi dari BBox skrip akuisisi asli.
Koordinat keluaran bukan batas administratif; ketelitian georeferensi perlu dicek
terhadap metadata GeoTIFF asli. pyproj dipakai jika tersedia; pada Linux tersedia
fallback PROJ system (opsional), tanpa mengunduh atau menjalankan program luar.
"""
from __future__ import annotations
import ctypes as C
import ctypes.util
import numpy as np
import json
from pathlib import Path

BBOX_WGS84=(98.762798,3.498,98.804083,3.534581)
EPSG="EPSG:32647"


def transform_xy(x,y,source="EPSG:4326",target=EPSG):
    try:
        from pyproj import Transformer
    except ImportError:
        Transformer=None
    if Transformer:
        return Transformer.from_crs(source,target,always_xy=True).transform(x,y)
    # PROJ C API fallback untuk lingkungan dengan libproj tetapi tanpa pyproj.
    # API proj_trans_generic beroperasi pada array x/y float64.
    libpath=ctypes.util.find_library("proj")
    if not libpath:
        raise ImportError("Instal pyproj: python -m pip install pyproj")
    lib=C.CDLL(libpath)
    ptr=C.c_void_p
    lib.proj_context_create.restype=ptr
    lib.proj_context_destroy.argtypes=[ptr]
    lib.proj_create_crs_to_crs.argtypes=[ptr,C.c_char_p,C.c_char_p,ptr]
    lib.proj_create_crs_to_crs.restype=ptr
    lib.proj_normalize_for_visualization.argtypes=[ptr,ptr]
    lib.proj_normalize_for_visualization.restype=ptr
    lib.proj_destroy.argtypes=[ptr]
    lib.proj_trans_generic.argtypes=[ptr,C.c_int,C.POINTER(C.c_double),C.c_size_t,C.c_size_t,
                                     C.POINTER(C.c_double),C.c_size_t,C.c_size_t,
                                     ptr,C.c_size_t,C.c_size_t,ptr,C.c_size_t,C.c_size_t]
    lib.proj_trans_generic.restype=C.c_size_t
    bx,by=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    shape=bx.shape; a=np.ascontiguousarray(bx).copy().ravel();b=np.ascontiguousarray(by).copy().ravel()
    ctx=lib.proj_context_create()
    p=lib.proj_create_crs_to_crs(ctx,source.encode(),target.encode(),None)
    if not p:
        lib.proj_context_destroy(ctx)
        raise ValueError(f"Transform tidak tersedia: {source} -> {target}")
    norm=lib.proj_normalize_for_visualization(ctx,p)
    try:
        if not norm:
            raise ValueError("Normalisasi PROJ gagal")
        done=lib.proj_trans_generic(norm,1,a.ctypes.data_as(C.POINTER(C.c_double)),8,a.size,
                                    b.ctypes.data_as(C.POINTER(C.c_double)),8,b.size,
                                    None,0,0,None,0,0)
        if done!=a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Koordinat tidak dapat diproyeksikan")
    finally:
        if norm:lib.proj_destroy(norm)
        lib.proj_destroy(p)
        lib.proj_context_destroy(ctx)
    if shape==():return float(a[0]),float(b[0])
    return a.reshape(shape),b.reshape(shape)


def projected_bounds():
    x0,y0=transform_xy(*BBOX_WGS84[:2])
    x1,y1=transform_xy(*BBOX_WGS84[2:])
    return float(x0),float(y0),float(x1),float(y1)


def centers(shape,rows,cols):
    h,w=shape;x0,y0,x1,y1=projected_bounds()
    return x0+(np.asarray(cols)+.5)*(x1-x0)/w,y1-(np.asarray(rows)+.5)*(y1-y0)/h


def sample_lonlat(shape,rows,cols):
    x,y=centers(shape,rows,cols)
    return transform_xy(x,y,EPSG,"EPSG:4326")


def bbox_geojson(path):
    x0,y0,x1,y1=BBOX_WGS84
    geo={"type":"FeatureCollection","features":[{"type":"Feature","properties":{
        "nama":"Bingkai studi BBox Deli Tua (bukan batas administratif)",
        "sumber":"Koordinat BBox dari skrip akuisisi proyek"},
        "geometry":{"type":"Polygon","coordinates":[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]}}]}
    Path(path).write_text(json.dumps(geo,ensure_ascii=False,indent=2),encoding="utf-8")


def points_geojson(path, rows, shape):
    """Ekspor titik kandidat ke WGS84, dengan georeferensi rekonstruksi."""
    lon,lat=sample_lonlat(shape,[r["baris_y"] for r in rows],[r["kolom_x"] for r in rows])
    feat=[]
    for row,x,y in zip(rows,lon,lat):
        feat.append({"type":"Feature","properties":dict(row,georeferensi="BBox rekonstruksi; belum diverifikasi"),
                     "geometry":{"type":"Point","coordinates":[float(x),float(y)]}})
    Path(path).write_text(json.dumps({"type":"FeatureCollection","features":feat},ensure_ascii=False),encoding="utf-8")
