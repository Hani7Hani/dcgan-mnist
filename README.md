# DCGAN on MNIST

A from-scratch implementation of a Deep Convolutional GAN (DCGAN) that learns to generate handwritten digits by training two networks against each other.

## How it works

A GAN is really two models locked in a contest:

- **Generator** — starts from a random 100-dimensional noise vector and upsamples it (`Dense` → `Conv2DTranspose` x3) into a 28×28 image, trying to make it pass as a real MNIST digit.
- **Discriminator** — a standard CNN that looks at an image and decides: real or generated?

They're trained together. Every step, the discriminator gets a little better at spotting fakes, and the generator gets a little better at fooling it. Neither one "wins" outright — the goal is for them to reach a rough equilibrium where the generator's output looks convincingly like real digits.

## Architecture at a glance

| Model | Parameters | Structure |
|---|---|---|
| Generator | 2,330,944 | Dense → 3× Conv2DTranspose (with BatchNorm + LeakyReLU), tanh output |
| Discriminator | 212,865 | 2× Conv2D (with LeakyReLU + Dropout) → Flatten → Dense(1) |

## Training details

- Dataset: MNIST (60,000 training images), pixels normalized to [-1, 1]
- Batch size: 256
- Epochs: 50
- Optimizer: Adam (lr=1e-4) for both networks
- Loss: Binary cross-entropy (standard adversarial loss)

Every epoch, the notebook generates a 4×4 grid of sample digits from a fixed noise seed, so you can visually track how the generator's output evolves — from noise, to blobs, to recognizable digit shapes.

## Getting started

```bash
pip install -r requirements.txt
```

Main dependency: `tensorflow`

## Running it

Open the notebook and run all cells in order. Fair warning: with 50 epochs on CPU, training took roughly 2–4 minutes per epoch in the original run (~3 hours total) — a GPU will cut this down dramatically. If you just want to see the pipeline work, dropping `EPOCHS` to something like 10–15 is enough to see recognizable digits emerge.

## What to look for

The generated image grids across epochs are the real story here — watch how they go from pure static to blurry digit-like shapes to (with enough epochs) fairly convincing 0–9 digits. If training becomes unstable (generator or discriminator loss collapsing to near-zero), that's the classic GAN failure mode worth reading up on — it usually means one network overpowered the other.
