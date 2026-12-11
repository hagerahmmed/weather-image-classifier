from runner import *
from keras.applications import MobileNetV2
def build():
    base=MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None)
    base.load_weights('weights/mnv2.h5'); base.trainable=False
    inp=keras.Input((224,224,3))
    x=augment()(inp); x=layers.Rescaling(1/127.5,offset=-1)(x)
    x=base(x,training=False); x=layers.GlobalAveragePooling2D()(x); x=layers.Dropout(0.3)(x)
    m=keras.Model(inp,layers.Dense(5,activation='softmax')(x),name='mnv2_tl')
    m.compile(keras.optimizers.Adam(1e-3),'sparse_categorical_crossentropy',metrics=[ACC()])
    return m
run('tl1',build,epochs_now=int(os.environ.get('EP',8)),total_epochs=8,lr_max=1e-3,warm=0)
