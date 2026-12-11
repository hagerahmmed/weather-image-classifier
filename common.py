import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, tensorflow as tf, keras, json
from keras import layers
CLASSES=['cloudy','foggy','rainy','shine','sunrise']
tf.keras.utils.set_random_seed(42)
d=np.load('data.npz',allow_pickle=True)
X,y=d['X'],d['y']; tr,va,te=d['tr'],d['va'],d['te']
def ds(idx,bs=32,shuffle=False):
    t=tf.data.Dataset.from_tensor_slices((X[idx].astype("float32"),y[idx].astype("int32")))
    if shuffle: t=t.shuffle(len(idx),seed=42,reshuffle_each_iteration=True)
    return t.batch(bs).prefetch(2)
def augment():
    return keras.Sequential([layers.RandomFlip('horizontal'),layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),layers.RandomContrast(0.2),layers.RandomBrightness(0.2,value_range=(0,255))],name='aug')
def save_hist(h,name):
    json.dump({k:[float(v) for v in vs] for k,vs in h.history.items()},open(f'out/{name}.json','w'))
ACC=lambda: keras.metrics.SparseCategoricalAccuracy(name='accuracy')
