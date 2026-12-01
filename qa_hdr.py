import os,re,json
base=r"C:\Users\14775\Desktop\DSH\遥感\遥感材料\baiduwangpan\遥感数据\baiduwangpan\遥感数据"
hsi=os.path.join(base,"HSI")
rows=[]
for f in sorted(os.listdir(hsi)):
    if not f.endswith(".hdr"): continue
    txt=open(os.path.join(hsi,f),encoding="latin-1").read()
    def g(k):
        m=re.search(r"^\s*"+k+r"\s*=\s*(.+)$",txt,re.M); return m.group(1).strip() if m else None
    s=int(g("samples")); l=int(g("lines")); b=int(g("bands")); dt=int(g("data type")); il=g("interleave")
    dtype={1:1,2:1,3:2,4:4,5:8,12:2,13:4}.get(dt,4)
    exp=s*l*b*dtype
    stem=f[:-4]
    for cand in [stem, stem+"2.tif"]:
        p=os.path.join(hsi,cand)
        if os.path.exists(p):
            sz=os.path.getsize(p)
            rows.append(dict(file=cand,samples=s,lines=l,bands=b,dtype=dt,interleave=il,size=sz,expected=exp,ratio=round(sz/exp,6),
                             mapinfo=(g("map info") or "")[:120]))
print(json.dumps(rows,indent=1,ensure_ascii=False))
print("---- wavelengths ----")
txt=open(os.path.join(hsi,"raw_1200_rd_rf_or.hdr"),encoding="latin-1").read()
m=re.search(r"wavelength = \{(.*?)\}",txt,re.S) or re.search(r"wavelength = \{(.*)",txt,re.S)
wl=[float(x) for x in m.group(1).replace("\n"," ").split(",") if x.strip()]
print("n",len(wl),"min",wl[0],"max",wl[-1],"step",round((wl[-1]-wl[0])/(len(wl)-1),3))
print("keys:",[k for k in txt.split("\n") if "=" in k and len(k)<60])
