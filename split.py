import glob, os, numpy as np, json
from PIL import Image
from sklearn.model_selection import train_test_split
classes=['cloudy','foggy','rainy','shine','sunrise']
X=[];y=[];paths=[]
for i,c in enumerate(classes):
    for f in sorted(glob.glob(f'clean/{c}/*.jpg')):
        im=Image.open(f).convert('RGB').resize((224,224),Image.BILINEAR)
        X.append(np.asarray(im,dtype=np.uint8)); y.append(i); paths.append(f)
X=np.stack(X); y=np.array(y); paths=np.array(paths)
idx=np.arange(len(y))
tr,tmp=train_test_split(idx,test_size=0.30,stratify=y,random_state=42)
va,te=train_test_split(tmp,test_size=0.50,stratify=y[tmp],random_state=42)
np.savez_compressed('data.npz',X=X,y=y,paths=paths,tr=tr,va=va,te=te)
print(X.shape,len(tr),len(va),len(te))
for n,s in [('train',tr),('val',va),('test',te)]: print(n,np.bincount(y[s]))
