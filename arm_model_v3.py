# -*- coding: utf-8 -*-

import tensorflow as tf
import glob, imageio, matplotlib.pyplot as plt, numpy as np, os, PIL, time
from tensorflow.keras import layers
from IPython import display
from requests_futures.sessions import FuturesSession
from io import BytesIO
from PIL import Image
from google.colab import drive

drive.mount('/content/drive')

def image_to_2d_array(img):
    width, height = img.size
    pixel_values = list(img.getdata())
    if img.mode != 'L':
        pixel_values = [sum(pix)/len(pix) for pix in pixel_values]
    return [pixel_values[i * width:(i + 1) * width] for i in range(height)]

train_images = []

session = FuturesSession(max_workers=10)
futures = []

num_images = 6000
group_size = 50
i = 4

for j in range(0, num_images, group_size):
    urls = [f"http://cn442.storrs.hpc.uconn.edu:2880/Gluex/resilient/simulation/GANsim-3-2024/images/f{i}e{j+k}d.png"
            for k in range(group_size)]
    futures.extend([session.get(url, stream=True) for url in urls])

count = 0
for future in futures:
    image = future.result()
    if image.status_code == 200:
        train_images.append(image_to_2d_array(Image.open(BytesIO(image.content))))
        print(f'drive/MyDrive/detector_images/image{i}_{count}.png')
    count += 1

test_train_images = []
for file in os.listdir("drive/MyDrive/detector_images"):
    test_train_images.append(image_to_2d_array(Image.open("drive/MyDrive/detector_images/"+file)))

train_images = np.asarray(test_train_images).reshape(-1, 129, 129, 1).astype('float32')
train_images = -1 * train_images
rescaled_train_images = (train_images - 127.5) / 127.5

BUFFER_SIZE = len(rescaled_train_images)
BATCH_SIZE = 256
train_dataset = tf.data.Dataset.from_tensor_slices(rescaled_train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

print(len(train_images))

# --------------------------
#        Models
# --------------------------

def make_generator_model():
    model = tf.keras.Sequential()
    model.add(layers.Dense(8 * 8 * 256, use_bias=False, input_shape=(100,)))
    model.add(layers.BatchNormalization()); model.add(layers.LeakyReLU())
    model.add(layers.Reshape((8, 8, 256)))

    model.add(layers.Conv2DTranspose(128, 5, strides=2, padding='same', use_bias=False))
    model.add(layers.BatchNormalization()); model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(64, 5, strides=2, padding='same', use_bias=False))
    model.add(layers.BatchNormalization()); model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(32, 5, strides=2, padding='same', use_bias=False))
    model.add(layers.BatchNormalization()); model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(16, 5, strides=2, padding='same', use_bias=False))
    model.add(layers.BatchNormalization()); model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(1, 5, strides=1, padding='same', use_bias=False, activation='tanh'))
    model.add(layers.experimental.preprocessing.Resizing(129, 129))

    return model

generator = make_generator_model()

noise = tf.random.normal([1, 100])
generated_image = generator(noise, training=False)
plt.imshow(generated_image[0, :, :, 0], cmap='gray')

def make_discriminator_model():
    model = tf.keras.Sequential()
    model.add(layers.Conv2D(64, 5, strides=2, padding='same', input_shape=[129, 129, 1]))
    model.add(layers.LeakyReLU(0.2)); model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, 5, strides=2, padding='same'))
    model.add(layers.LeakyReLU(0.2)); model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(256, 5, strides=2, padding='same'))
    model.add(layers.LeakyReLU(0.2)); model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation='sigmoid'))
    return model

discriminator = make_discriminator_model()
print(discriminator(generated_image))

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    return (cross_entropy(tf.ones_like(real_output), real_output) +
            cross_entropy(tf.zeros_like(fake_output), fake_output))

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

checkpoint_dir = './training_checkpoints'
checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
                                 discriminator_optimizer=discriminator_optimizer,
                                 generator=generator,
                                 discriminator=discriminator)

# --------------------------
#        Training
# --------------------------

EPOCHS = 70
noise_dim = 100
num_examples_to_generate = 4

gen_arr, disc_arr = [], []
seed = tf.random.normal([num_examples_to_generate, noise_dim])

def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, noise_dim])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)
        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)
        gen_arr.append(gen_loss.numpy()); disc_arr.append(disc_loss.numpy())

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

def generate_and_save_images(model, epoch, test_input):
    predictions = model(test_input, training=False)
    fig = plt.figure(figsize=(4, 4))
    for i in range(predictions.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.imshow(predictions[i, :, :, 0] * 127.5 + 127.5, cmap='gray')
        plt.axis('off')
    plt.savefig(f'image_at_epoch_{epoch:04d}.png')
    plt.show()

def train(dataset, epochs):
    for epoch in range(epochs):
        start = time.time()
        for image_batch in dataset:
            train_step(image_batch)

        display.clear_output(wait=True)
        generate_and_save_images(generator, epoch + 1, seed)

        if (epoch + 1) % 15 == 0:
            checkpoint.save(file_prefix=os.path.join(checkpoint_dir, "ckpt"))

        print(f'Epoch {epoch+1}, time {time.time() - start:.2f}s')

    display.clear_output(wait=True)
    generate_and_save_images(generator, epochs, seed)

train(train_dataset, EPOCHS)

epochs = [i for i in range(1, EPOCHS * len(train_dataset) + 1)]
plt.plot(epochs, gen_arr)
plt.ylabel("Generator Loss")
plt.xlabel("Training Epoch")

checkpoint.restore(tf.train.latest_checkpoint(checkpoint_dir))

def display_image(epoch_no):
    return PIL.Image.open(f'image_at_epoch_{epoch_no:04d}.png')

display_image(70)

anim_file = 'dcgan.gif'
with imageio.get_writer(anim_file, mode='I') as writer:
    filenames = sorted(glob.glob('image*.png'))
    for filename in filenames:
        writer.append_data(imageio.imread(filename))
    writer.append_data(imageio.imread(filenames[-1]))

import tensorflow_docs.vis.embed as embed
embed.embed_file(anim_file)
