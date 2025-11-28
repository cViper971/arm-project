# Generative Modeling of GlueX Barrel Calorimeter Signals

This repository contains a deep generative modeling pipeline designed to learn and reproduce the response of the GlueX barrel calorimeter using a Deep Convolutional Generative Adversarial Network (DCGAN). The goal is to evaluate whether a data-driven generative model can approximate detector-level response patterns with enough fidelity to support simulation workflows and reconstruction validation for GlueX physics analyses.

## Overview

The GlueX experiment relies heavily on detector simulations to interpret photoproduction events, including those involving exotic mesons. Traditional GEANT-based simulations (such as hdgeant4) provide detailed physics modeling, but their accuracy varies across different subsystems.

This project explores an alternative approach: training a generative model directly on calorimeter hit images. By learning the empirical distribution of detector outputs, the model attempts to synthesize realistic hit patterns from random latent noise. If successful, such a framework could offer a fast, flexible, and potentially more accurate complement to conventional simulation.

## Model Description

The model follows the canonical DCGAN architecture.

### Generator
- Fully connected projection into an 8×8×256 latent volume  
- Progressive upsampling using Conv2DTranspose layers  
- Batch normalization and LeakyReLU activations  
- Final 129×129×1 output with `tanh` activation  

### Discriminator
- Three convolutional downsampling stages  
- LeakyReLU nonlinearities  
- Dropout for adversarial stability  
- Dense classification head producing a real/fake probability  

Both networks are implemented in TensorFlow 2.x using Keras.

## Data Pipeline

The dataset consists of 16,864 grayscale calorimeter hit images (129×129).  
All images are normalized to the range [-1, 1] and loaded through a TensorFlow data pipeline that performs shuffling, batching, and efficient GPU feeding.

## Training Behavior

Training uses binary cross-entropy losses with Adam optimizers. During adversarial training:

- The discriminator rapidly learns coarse detector-like features  
- The generator attempts to reproduce these features from random noise  
- Losses oscillate in typical GAN fashion  
- Generated samples are saved across epochs for evaluation  

The final model captures some high-level structure but does not fully converge to realistic calorimeter hit patterns, illustrating the difficulty of modeling sparse detector responses with standard GANs.

## Future Directions

Potential improvements include:

- Transitioning to diffusion-based generative models  
- Conditioning the generator on physics parameters (energy, position, particle hypothesis)  
- Incorporating attention-based or U-Net architectures  
- Increasing dataset scale and variety  
- Applying physics-informed loss functions or hybrid ML/simulation techniques  

This repository provides a complete pipeline for data-driven detector modeling and forms a foundation for developing more advanced generative simulation tools.

## Repository Contents

- `gan_training.ipynb` — Full training workflow  
- `training_checkpoints/` — Saved generator and discriminator weights  
- `detector_images/` — Training dataset (not included publicly)  
- `image_at_epoch_XXXX.png` — Generator outputs across training  
- `dcgan.gif` — Animation of generator progression  
