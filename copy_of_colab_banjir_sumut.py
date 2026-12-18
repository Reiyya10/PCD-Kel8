"""Akuisisi CDSE Sentinel-1 + analisis; skrip Python pengganti ekspor Colab lama.

Secara default mengolah 7 NPY bawaan secara offline. Hanya --download mengakses API.
Kredensial dibaca dari environment/Colab Secrets, tidak disimpan pada repo.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
from analisis_lengkap import DATES,run
from grid import BBOX_WGS84

EVALSCRIPT="""
//VERSION=3
function setup() {
  return {input: [{bands: ["VV", "dataMask"]}],
          output: {bands: 2, sampleType: "FLOAT32"}};
}
function evaluatePixel(s) { return [s.VV, s.dataMask]; }
"""

def get_secret(name):
    value=os.environ.get(name)
    if not value:
        try:
            from google.colab import userdata
            value=userdata.get(name)
        except Exception:
            value=None
    if not value:
        raise RuntimeError(f"Isi {name} pada environment atau Colab Secrets terlebih dahulu.")
    return value

def download(data_dir,force=False):
    # Hanya dibutuhkan untuk download, bukan analisis offline.
    try:
        from sentinelhub import SHConfig,DataCollection,SentinelHubRequest,BBox,CRS,MimeType,bbox_to_dimensions
    except ImportError as e:
        raise RuntimeError("Instal requirements-acquisition.txt untuk download CDSE") from e
    config=SHConfig()
    config.sh_client_id=get_secret("CDSE_ID")
    config.sh_client_secret=get_secret("CDSE_SECRET")
    config.sh_base_url="https://sh.dataspace.copernicus.eu"
    config.sh_token_url="https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    data_dir=Path(data_dir);data_dir.mkdir(parents=True,exist_ok=True)
    aoi=BBox(BBOX_WGS84,crs=CRS.WGS84).transform(CRS(32647))
    size=bbox_to_dimensions(aoi,resolution=10)
    s1=DataCollection.SENTINEL1_IW.define_from("s1_cdse",service_url=config.sh_base_url)
    records=[]
    for name,_ in DATES:
        dst=data_dir/f"{name}.npy"
        date=name[-8:];date=f"{date[:4]}-{date[4:6]}-{date[6:]}"
        interval=(date+"T23:00:00Z",date+"T23:30:00Z")
        record={"scene":name,"requested_interval_utc":interval,"orbit_requested":"DESCENDING",
                "backCoeff":"SIGMA0_ELLIPSOID","orthorectify":True,"dem":"COPERNICUS_30",
                "product_id":None,"actual_acquisition_utc":None}
        if dst.exists() and not force:
            record["status"]="file sudah ada; metadata produk belum diverifikasi"
        else:
            request=SentinelHubRequest(evalscript=EVALSCRIPT,
                input_data=[SentinelHubRequest.input_data(data_collection=s1,time_interval=interval,
                    other_args={"dataFilter":{"orbitDirection":"DESCENDING"},
                        "processing":{"backCoeff":"SIGMA0_ELLIPSOID","orthorectify":True,"demInstance":"COPERNICUS_30"}})],
                responses=[SentinelHubRequest.output_response("default",MimeType.TIFF)],
                bbox=aoi,size=size,config=config,data_folder=str(data_dir/"raw_cdse"/name))
            arr=request.get_data(save_data=True)[0]
            if arr.ndim!=3 or arr.shape[2]!=2 or not np.any(arr[...,1]>0):
                raise RuntimeError(f"Scene tidak memiliki data valid: {name}; periksa interval/orbit di CDSE")
            tmp=dst.with_suffix(".tmp.npy");np.save(tmp,arr);tmp.replace(dst)
            record["status"]="diunduh; ID produk/jam aktual perlu dicatat dari metadata CDSE"
            record["shape"]=list(arr.shape)
        records.append(record);print(name,record["status"])
    (data_dir/"metadata_akuisisi.json").write_text(json.dumps({"bbox_wgs84":BBOX_WGS84,
                "projected_size_requested":list(size),"records":records},indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download",action="store_true",help="Unduh via API CDSE")
    p.add_argument("--force",action="store_true",help="Izinkan mengganti NPY yang sudah ada")
    p.add_argument("--skip-analysis",action="store_true")
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--output",type=Path,default=Path("hasil_analisis"))
    p.add_argument("--aoi",type=Path);p.add_argument("--manual",type=Path)
    a=p.parse_args()
    if a.download:download(a.data_dir,a.force)
    if not a.skip_analysis:run(a.data_dir,a.output,a.aoi,a.manual)

if __name__=="__main__":main()
