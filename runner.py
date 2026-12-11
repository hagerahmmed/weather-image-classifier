from common import *
import time, math
def run(name, build, epochs_now, total_epochs, lr_max, lr_min=1e-6, warm=0):
    last=f'out/{name}_last.keras'; hp=f'out/{name}.json'
    hist=json.load(open(hp)) if os.path.exists(hp) else {}
    done=len(hist.get('loss',[]))
    m=keras.models.load_model(last) if os.path.exists(last) else build()
    best=max(hist.get('val_accuracy',[0]))
    class LR(keras.callbacks.Callback):
        def on_epoch_begin(s,e,logs=None):
            g=done+e
            lr=lr_min+(lr_max-lr_min)*0.5*(1+math.cos(math.pi*g/total_epochs))
            if g<warm: lr=lr_max*(g+1)/(warm+1)
            m.optimizer.learning_rate.assign(lr)
    class Best(keras.callbacks.Callback):
        def on_epoch_end(s,e,logs=None):
            nonlocal best
            if logs['val_accuracy']>=best: best=logs['val_accuracy']; m.save(f'out/{name}_best.keras')
    n=min(epochs_now,total_epochs-done)
    t=time.time()
    h=m.fit(ds(tr,shuffle=True),validation_data=ds(va),epochs=n,callbacks=[LR(),Best()],verbose=2)
    m.save(last)
    for k,v in h.history.items(): hist.setdefault(k,[]).extend(float(x) for x in v)
    json.dump(hist,open(hp,'w'))
    print(f'{name}: epochs {done+n}/{total_epochs}  best_val_acc={best:.4f}  chunk_time={time.time()-t:.0f}s')
