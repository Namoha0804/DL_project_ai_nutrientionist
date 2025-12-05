import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, InceptionV3, MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import json
import os


data_dir = "archive/Indian Food Images/Indian Food Images"
img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='training'
)

val_gen = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='validation'
)


def build_model(base_model):
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    preds = Dense(train_gen.num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=preds)
    return model




models_to_train = {
    "ResNet50": ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3)),
    "InceptionV3": InceptionV3(weights='imagenet', include_top=False, input_shape=(224,224,3)),
    "MobileNetV2": MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
}

results = {}




for name, base_model in models_to_train.items():
    print(f"\n🚀 Training {name} ...")
    model = build_model(base_model)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-5, verbose=1),
        ModelCheckpoint(f'best_{name.lower()}_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=70,  # smaller for multi-model training
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate and store accuracy
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    results[name] = round(val_acc * 100, 2)
    print(f"✅ {name} Validation Accuracy: {results[name]}%")

    # Save model
    model.save(f'{name.lower()}_final.keras')

# -------------------------
# 5. Save Class Indices and Accuracy Summary
# -------------------------
class_indices = {v: k for k, v in train_gen.class_indices.items()}
with open('class_indices.json', 'w') as f:
    json.dump(class_indices, f)

with open('model_accuracies.json', 'w') as f:
    json.dump(results, f, indent=2)

# Print Summary
print("\n📊 Model Accuracy Comparison:")
for model_name, acc in results.items():
    print(f"{model_name}: {acc}%")

best_model = max(results, key=results.get)
print(f"\n🏆 Best Model: {best_model} with Accuracy {results[best_model]}%")