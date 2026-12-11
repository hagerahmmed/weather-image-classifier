from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score
paths=d['paths']
res={}
for name,f in [('Baseline CNN','out/baseline_best.keras'),('MobileNetV2 (frozen)','out/tl1_best.keras'),('MobileNetV2 (fine-tuned)','out/tl2_best.keras')]:
    m=keras.models.load_model(f)
    p=m.predict(X[te].astype('float32'),batch_size=32,verbose=0)
    pv=m.predict(X[va].astype('float32'),batch_size=32,verbose=0)
    pred=p.argmax(1)
    res[name]=dict(test_acc=float((pred==y[te]).mean()),val_acc=float((pv.argmax(1)==y[va]).mean()),
                   macro_f1=float(f1_score(y[te],pred,average='macro')),probs=p)
    print(name,'val %.4f test %.4f macroF1 %.4f'%(res[name]['val_acc'],res[name]['test_acc'],res[name]['macro_f1']))
np.save('out/test_probs_ft.npy',res['MobileNetV2 (fine-tuned)']['probs'])
json.dump({k:{a:b for a,b in v.items() if a!='probs'} for k,v in res.items()},open('out/results.json','w'),indent=1)
# confusion matrices
fig,ax=plt.subplots(1,2,figsize=(11,4.6))
for a,name in zip(ax,['Baseline CNN','MobileNetV2 (fine-tuned)']):
    pred=res[name]['probs'].argmax(1); cm=confusion_matrix(y[te],pred)
    a.imshow(cm,cmap='Blues'); a.set_title(f"{name}\ntest acc = {res[name]['test_acc']*100:.1f}%")
    a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_xticklabels(CLASSES,rotation=45); a.set_yticklabels(CLASSES)
    a.set_xlabel('Predicted'); a.set_ylabel('True')
    for i in range(5):
        for j in range(5): a.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
plt.tight_layout(); plt.savefig('report/confusion_matrices.png',dpi=140); plt.close()
print(classification_report(y[te],res['MobileNetV2 (fine-tuned)']['probs'].argmax(1),target_names=CLASSES,digits=3))
open('report/classification_report.txt','w').write(classification_report(y[te],res['MobileNetV2 (fine-tuned)']['probs'].argmax(1),target_names=CLASSES,digits=3))
# curves
h0=json.load(open('out/baseline.json')); h1=json.load(open('out/tl1.json')); h2=json.load(open('out/tl2.json'))
fig,ax=plt.subplots(1,2,figsize=(11,4))
for a,k,t in zip(ax,['accuracy','loss'],['Accuracy','Loss']):
    a.plot(h0[k],label='baseline train',c='C0',ls='--'); a.plot(h0['val_'+k],label='baseline val',c='C0')
    tl=h1[k]+h2[k]; tlv=h1['val_'+k]+h2['val_'+k]
    a.plot(tl,label='MobileNetV2 train',c='C1',ls='--'); a.plot(tlv,label='MobileNetV2 val',c='C1')
    a.axvline(len(h1[k])-0.5,c='gray',ls=':'); a.set_title(t); a.set_xlabel('epoch'); a.legend()
plt.tight_layout(); plt.savefig('report/training_curves.png',dpi=140); plt.close()
# errors
pred=res['MobileNetV2 (fine-tuned)']['probs'].argmax(1); wrong=np.where(pred!=y[te])[0]
print('wrong',len(wrong))
fig,ax=plt.subplots(2,5,figsize=(15,6.5))
for a,i in zip(ax.ravel(),wrong[:10]):
    a.imshow(X[te][i]); a.axis('off'); pr=res['MobileNetV2 (fine-tuned)']['probs'][i]
    a.set_title(f"true: {CLASSES[y[te][i]]}\npred: {CLASSES[pred[i]]} ({pr.max()*100:.0f}%)",fontsize=10,color='red')
for a in ax.ravel()[len(wrong[:10]):]: a.axis('off')
plt.tight_layout(); plt.savefig('report/misclassified.png',dpi=120); plt.close()
from collections import Counter
print(Counter((CLASSES[y[te][i]],CLASSES[pred[i]]) for i in wrong).most_common())
