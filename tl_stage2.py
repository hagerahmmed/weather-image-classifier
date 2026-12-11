from runner import *
from keras.applications import MobileNetV2
def build():
    old=keras.models.load_model('out/tl1_best.keras')
    base=MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None)
    base.load_weights('weights/mnv2.h5')
    base.trainable=True
    for l in base.layers[:-int(os.environ.get('NUNF',60))]: l.trainable=False
    for l in base.layers:
        if isinstance(l,layers.BatchNormalization): l.trainable=False
    print('trainable base layers:',sum(l.trainable for l in base.layers))
    inp=keras.Input((224,224,3))
    x=augment()(inp); x=layers.Rescaling(1/127.5,offset=-1)(x)
    x=base(x,training=False); x=layers.GlobalAveragePooling2D()(x); x=layers.Dropout(0.3)(x)
    d=layers.Dense(5,activation='softmax'); out=d(x)
    m=keras.Model(inp,out,name='mnv2_ft')
    d.set_weights(old.layers[-1].get_weights())
    m.compile(keras.optimizers.Adam(2e-4),'sparse_categorical_crossentropy',metrics=[ACC()])
    return m
run('tl2',build,epochs_now=int(os.environ.get('EP',3)),total_epochs=10,lr_max=2e-4,lr_min=1e-6)
