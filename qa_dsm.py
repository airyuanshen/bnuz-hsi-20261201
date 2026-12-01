import tifffile, numpy as np
p=r"C:\Users\14775\Desktop\DSH\遥感\遥感材料\baiduwangpan\遥感数据\baiduwangpan\遥感数据\DSM\ZhuHai_AW3D30.TIF"
with tifffile.TiffFile(p) as tf:
    pg=tf.pages[0]
    print("shape",pg.shape,"dtype",pg.dtype,"compression",pg.compression)
    for tag in pg.tags.values():
        if tag.code in (33550,33922,34735,34736,34737,42113):
            print(tag.name, str(tag.value)[:400])
print(open(r"C:\Users\14775\Desktop\DSH\遥感\遥感材料\baiduwangpan\遥感数据\baiduwangpan\遥感数据\DSM\ZhuHai_AW3D30.tfw").read())
a=tifffile.imread(p)
print("min/max",np.nanmin(a),np.nanmax(a),"nodata?",np.sum(a<=-9999))
