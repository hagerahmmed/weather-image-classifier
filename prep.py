import os, glob, hashlib, shutil, json
from PIL import Image
import numpy as np
SRC='shivang/dataset'; OUT='clean'
classes=['cloudy','foggy','rainy','shine','sunrise']
if os.path.exists(OUT): shutil.rmtree(OUT)
seen={}; stats={}
for c in classes:
    os.makedirs(f'{OUT}/{c}')
    n=bad=dup=0
    for f in sorted(glob.glob(f'{SRC}/{c}/*')):
        try:
            im=Image.open(f); im.verify(); im=Image.open(f).convert('RGB')
        except Exception: bad+=1; continue
        # exact-content hash + perceptual (8x8 average hash) to catch near duplicates
        g=np.asarray(im.resize((16,16)).convert('L'),dtype=np.float32)
        h=hashlib.md5((g>g.mean()).tobytes()).hexdigest()
        if h in seen: dup+=1; continue
        seen[h]=f
        im.thumbnail((400,400))
        im.save(f'{OUT}/{c}/{n:04d}.jpg',quality=92); n+=1
    stats[c]=dict(kept=n,corrupt=bad,duplicates=dup)
print(json.dumps(stats,indent=1)); json.dump(stats,open('clean_stats.json','w'))
