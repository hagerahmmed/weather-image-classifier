from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.cm as cm
from keras.applications import MobileNetV2
m=keras.models.load_model('out/tl2_best.keras'); w=m.get_weights()
base=MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None)
dense=layers.Dense(5,activation='softmax')
inp=keras.Input((224,224,3)); x=layers.Rescaling(1/127.5,offset=-1)(inp); fm=base(x); out=dense(layers.GlobalAveragePooling2D()(fm))
gm=keras.Model(inp,[fm,out]); base.set_weights(w[:-2]); dense.set_weights(w[-2:])
def cam(img):
    t=tf.convert_to_tensor(img[None].astype('float32'))
    with tf.GradientTape() as tape:
        f,p=gm(t); k=tf.argmax(p[0]); s=p[:,k]
    g=tape.gradient(s,f); a=tf.reduce_mean(g,axis=(1,2))[:,None,None,:]
    c=tf.nn.relu(tf.reduce_sum(f*a,-1))[0].numpy(); c/= (c.max()+1e-8)
    return c,int(k),float(p[0][k])
probs=np.load('out/test_probs_ft.npy'); pred=probs.argmax(1); yt=y[te]
ok=[np.where((yt==c)&(pred==c))[0][1] for c in range(5)]; bad=list(np.where(pred!=yt)[0][:5])
fig,ax=plt.subplots(2,5,figsize=(16,7))
for r,idxs in enumerate([ok,bad]):
    for a,i in zip(ax[r],idxs):
        img=X[te][i]; c,k,pr=cam(img)
        hm=tf.image.resize(c[...,None],(224,224)).numpy()[...,0]
        a.imshow(img); a.imshow(hm,cmap='jet',alpha=0.45); a.axis('off')
        a.set_title(f"true: {CLASSES[yt[i]]} | pred: {CLASSES[k]} ({pr*100:.0f}%)",fontsize=9,color='green' if k==yt[i] else 'red')
plt.suptitle('Grad-CAM  (top: correct predictions, bottom: errors)'); plt.tight_layout(); plt.savefig('report/gradcam.png',dpi=120)
print('ok')
