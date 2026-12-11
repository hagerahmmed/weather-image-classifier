from runner import *
def build():
    inp=keras.Input((224,224,3))
    x=augment()(inp); x=layers.Resizing(96,96)(x); x=layers.Rescaling(1/255.)(x)
    for f in [24,48,96,128]:
        x=layers.Conv2D(f,3,padding='same',use_bias=False)(x); x=layers.BatchNormalization()(x); x=layers.ReLU()(x)
        x=layers.MaxPooling2D()(x); x=layers.Dropout(0.15)(x)
    x=layers.Conv2D(128,3,padding='same',use_bias=False)(x); x=layers.BatchNormalization()(x); x=layers.ReLU()(x)
    x=layers.GlobalAveragePooling2D()(x); x=layers.Dropout(0.4)(x)
    m=keras.Model(inp,layers.Dense(5,activation='softmax')(x),name='baseline_cnn')
    m.compile(keras.optimizers.Adam(1e-3),'sparse_categorical_crossentropy',metrics=[ACC()])
    return m
run('baseline',build,epochs_now=int(os.environ.get('EP',10)),total_epochs=30,lr_max=2e-3,warm=2)
