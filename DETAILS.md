# 🎨 How These Diffusion Models Work

This page explains the ideas behind both parts: fine-tuning Stable Diffusion (sections 2 and 3), and building a diffusion model from scratch (section 4). Section 5 covers the app. It starts with the basics: neural networks, a tiny noise predictor in PyTorch, backpropagation, the optimizer and the guards against overfitting. For setup steps, see the [README](README.md).

The whole path, with the section that explains each part:

![Fine-tuning: photos and captions are compressed and noised, the U-Net with LoRA predicts the noise, and only the LoRA weights change. From scratch: Fashion-MNIST images get one of 1,000 noise levels, and all of the U-Net's weights learn to predict the noise. Drawing: starting from noise made from the seed, the model predicts the noise with and without the prompt, moves toward the prompt and removes part of the noise, step after step, until the image is ready.](images/diffusion_inside.svg)

## 🧠 The basics

A short tour of the ideas the rest of the page builds on.

### 🧮 A neural network

A neural network is a long chain of simple calculations, each controlled by numbers called weights. A layer multiplies its inputs by its weights, adds them up and passes the result on. Between layers, a simple rule such as ReLU keeps positive values and turns negative ones into 0, which lets the chain describe curved, complicated patterns and not only straight lines. At the start the weights are random, so the output means nothing. Training adjusts them a little at a time until the output is useful. The from-scratch U-Net in part 2 has about 2.9 million weights, and Stable Diffusion's U-Net about 860 million.

### 🛠️ A tiny noise predictor in PyTorch

PyTorch is the Python library both parts use. The heart of a diffusion model is a network that looks at a noisy image and guesses the noise in it. A tiny version for 28×28 grayscale images:

```python
import torch.nn as nn

model = nn.Sequential(                          # noisy 1×28×28 image → its guessed noise, same size
    nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 1, 3, padding=1))
```

`Conv2d` slides small 3×3 filters over the image. The real U-Nets are much deeper, and they also receive the noise level and the prompt, so they know how much noise to look for and what the image should show.

### ↩️ Backpropagation: learning from the error

Each training step has four parts:

1. **Forward pass:** clean images get a random amount of fresh random noise, and the network guesses that noise.
2. **Loss:** one number measures how wrong the guess is, the average squared difference between the guessed and the real noise.
3. **Backpropagation:** PyTorch works backward through the chain of calculations and finds, for every weight, how the loss changes when that weight changes (its gradient). The gradient shows which way to move the weight, and how much it matters.
4. **Update:** the optimizer moves every weight a small step in the direction that lowers the loss.

```python
t = torch.randint(0, 1000, (len(images),))               # a random noise level for each image
a = alpha_bar[t].view(-1, 1, 1, 1)                       # how much of the image survives at that level
noise = torch.randn_like(images)                         # fresh random noise
noisy = a.sqrt() * images + (1 - a).sqrt() * noise       # the image partly covered by noise
loss = F.mse_loss(model(noisy), noise)                   # how wrong the guess of the noise is
optimizer.zero_grad()                                    # clear the previous step's gradients
loss.backward()                                          # backpropagation: a gradient for every weight
optimizer.step()                                         # move every weight to lower the loss
```

Part 1 repeats this 400 times on one image at a time. Part 2 repeats it over all 60,000 training images 20 times, in batches of 128.

### 🧭 The optimizer: AdamW

The optimizer decides how big each weight's step is. Both parts use **AdamW**. It gives every weight its own step size, based on how large and how steady its recent gradients have been, so weights with small or noisy gradients still learn at a sensible pace. It also shrinks every weight slightly toward zero at each step (weight decay, 0.01 here), so weights stay small unless the data really needs them large.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)    # part 2, with the default weight decay of 0.01
```

The learning rate, the size of the steps, follows a cosine curve in both parts: it falls smoothly to zero by the end, after a short warm-up in part 2.

### 🛡️ Less overfitting

Overfitting means a model memorizes its training images instead of learning what holds for new ones. A fine-tuned model that overfits redraws its training photos instead of following new prompts. These techniques work against it here:

| | Technique | What it does | Used in |
|---|---|---|---|
| 🤏 | A small LoRA | Only 1.6 million weights are trained, about 0.2% of the U-Net's, while the base model stays frozen, so there is little room to memorize | Part 1 |
| ⏳ | Short training | 400 steps on 200 images show each image about twice | Part 1 |
| 🔀 | Random flips | Each training image is mirrored at random, so the model sees two versions of it | Part 1 |
| 🌧️ | Fresh noise | Every step draws a new noise level and new noise for each image, so the model never sees the same noisy image twice | Both parts |
| ⚖️ | Weight decay | AdamW shrinks every weight a little at each step, which favors simpler solutions | Both parts |
| 🗣️ | Varied prompts | Each category has several wordings, picked at random, so the model learns the meaning rather than one exact sentence | Part 2 |
| 🔇 | Dropped prompts | One training image in ten is shown without its prompt. Guidance needs this, and it also keeps the model from leaning on the prompt alone | Part 2 |
| 〰️ | A smoothed copy | Drawing uses an average of the weights over recent steps (EMA), which evens out the ups and downs of single steps | Part 2 |
| 🔒 | Held-out images | 6 flower or bird photos stay out of fine-tuning and serve image to image and image to text. Part 2's match score uses the 10,000 test images | Both parts |

## 🌫️ 1. Diffusion models and Stable Diffusion

### How a diffusion model works

A diffusion model learns to create images by learning to remove noise.

During training, a clean image is gradually covered with random noise until nothing recognizable is left, like a photo dissolving into TV static. The model's job is to look at a noisy image and work out which part of it is noise. To create a new image, the process runs in reverse: start from pure noise, and remove a little at a time until a picture appears.

### From image to noise, and back

The two directions work differently:

- ➡️ **Image to noise, a set formula that needs no training:** noise is mixed into a clean image in a set proportion. The noise level, from 0 to 999, decides the mix: at low levels the image dominates, and at level 999 almost only noise is left. Any level can be reached in one go.
- ⬅️ **Noise to image, the part the model learns:** the network sees a noisy image and its level, and guesses the noise in it. Taking that guess away gives an estimate of the clean image, which is noised again slightly less, and this repeats until the picture is clean.

Training teaches only the second direction, and uses the first to make its examples: take a real image, add noise at a random level, and ask the network to find exactly that noise. From Part 2, in simplified form:

```python
# Image → noise: mix at level t; alpha_bars[t] falls from almost 1 at level 0 to almost 0 at level 999
a = alpha_bars[t]
noisy = a.sqrt() * image + (1 - a).sqrt() * noise

# Training: the network learns to find the noise that was added
loss = F.mse_loss(net(noisy, t, text), noise)
```

```python
# Noise → image: start from pure noise and step down from level 999 to 0, in 50 steps
x = torch.randn(1, 1, 28, 28)
for t, t_next in steps:                                         # 999 → 979 → 958 → … → 0
    noise = net(x, t, text)                                     # guess the noise at this level
    clean = (x - (1 - alpha_bars[t]).sqrt() * noise) / alpha_bars[t].sqrt()   # take it away
    x = alpha_bars[t_next].sqrt() * clean + (1 - alpha_bars[t_next]).sqrt() * noise   # slightly less noise
```

Stable Diffusion works the same way on the VAE's compressed 64×64 block, with 25 steps by default. Guidance, which mixes a guess with the prompt and one without it at each step, is explained in section 4.

### How attention helps remove noise

A convolution looks at only a small 3×3 patch at a time. To remove noise well, the model also has to keep the whole picture consistent: both sleeves of a shirt should match, and a shoe's sole should run its full length. Attention gives every spot a view of the whole image:

- 👁️ **Self-attention:** each spot compares itself with every other spot and borrows from the ones that fit best. Part 2 does this on its 7×7 grid, where 49 spots each see all the others.
- 🎯 **Cross-attention:** in Stable Diffusion, each spot also looks at the prompt's numbers, which is how the words steer the drawing (see "How text and images meet" in section 5).

From Part 2's `SelfAttention`, in simplified form, with the cross-attention line in principle:

```python
spots = x.flatten(2).transpose(1, 2)                      # the 7×7 grid as 49 spots, (batch, 49, channels)
out, _ = attn(spots, spots, spots)                        # self-attention: spots look at all other spots
x = x + out.transpose(1, 2).reshape(b, c, 7, 7)           # add what they found to the image

out, _ = attn(spots, prompt_rows, prompt_rows)            # cross-attention: spots look at the prompt
```

### What Stable Diffusion adds

Working directly on full-size images is slow, so Stable Diffusion works on a small compressed version of the image instead. A text prompt then guides each step of noise removal. It has three parts:

| Part | What it does | Download size |
|---|---|---|
| Text encoder (CLIP) | Turns the prompt into numbers the model can use | 492 MB |
| U-Net | Predicts the noise at each step, guided by the prompt | 3.44 GB |
| VAE | Compresses a 512×512 image to 64×64, and expands it back at the end | 335 MB |

The VAE and the U-Net play very different roles:

| | VAE | U-Net |
|---|---|---|
| Its role | Packs the picture into a small block of numbers, and unpacks it into a full picture | Removes the noise from that block, a little at each step |
| When it runs | Once at the start, for training photos and image to image, and once at the end | At every step, 25 by default |
| Reads the prompt | No | Yes, through cross-attention |
| Changed by the LoRA | No, it stays frozen | Yes, in its attention layers |

In short: the VAE packs and unpacks the picture, and the U-Net does the drawing in between. Part 2's small model has no VAE, because its 28×28 images are small enough for the U-Net to work on directly.

## 🔧 2. Fine-tuning Stable Diffusion

### The goal

Fine-tuning adapts a trained model using new examples, so it does not have to learn everything again. Here, the aim is to shift Stable Diffusion's images toward the look of a set of real flower or bird photos.

Fine-tuning is the usual choice because training a diffusion model from scratch takes millions of images and a large amount of GPU time, as the model must first learn what the visual world looks like. Fine-tuning reuses all of that knowledge, so a small dataset and a few minutes on a free GPU are enough to adjust its style, as the 200 images and 400 steps here show.

Stable Diffusion 1.5 is used because its fine-tuning fits on a free T4 GPU in a few minutes. Image models several times its size fine-tune much more slowly on the same GPU, or do not fit.

### In brief: how LoRA adds the flowers

Stable Diffusion already knows how to draw. LoRA keeps all of that frozen and adds a thin correction beside each attention
layer. Training on 200 flower photos and their captions changes only these corrections, so the model keeps everything it
knew and adds the look of the flowers on top.

![One layer with LoRA: the input goes through the frozen attention layer from Stable Diffusion and, beside it, through LoRA's two small trained parts, Down (768 numbers in, 8 out) and Up (8 in, 320 out, starting at zero). The two results are added, so the output is the original result plus a small correction. Training on 200 flower photos and captions changes only LoRA, saved as a 6.1 MB file.](images/lora_layer.svg)

The idea in a few lines of PyTorch (an illustration, not the training code):

```python
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, frozen, rank=8):
        super().__init__()
        self.frozen = frozen.requires_grad_(False)                    # the original layer, never changed
        self.down = nn.Linear(frozen.in_features, rank, bias=False)   # 768 numbers in, 8 out
        self.up = nn.Linear(rank, frozen.out_features, bias=False)    # 8 in, 320 out
        nn.init.zeros_(self.up.weight)                                # starts with no effect at all

    def forward(self, x):
        return self.frozen(x) + self.up(self.down(x))                 # original result + small learned correction
```

How the app uses it, from `app.py`:

```python
# Text to image and image to image: the base model plus the 6.1 MB LoRA file
pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name="finetuned")
img2img_pipe = StableDiffusionImg2ImgPipeline.from_pipe(pipe, dtype=DTYPE)   # shares the same model and LoRA

# Image to text: BLIP writes the caption, so the LoRA is not involved
output = captioner.generate(**inputs, max_new_tokens=max_new_tokens)
```

| Mode | What happens | Uses the LoRA |
|---|---|---|
| Text to image | Starts from pure noise and removes it step by step, guided by the prompt | Yes |
| Image to image | Starts from the given image with some noise added, then the same steps | Yes |
| Image to text | BLIP, a separate captioning model, describes the image | No |

### Why LoRA

Retraining the whole 3.44 GB U-Net would need far more time and memory than a free GPU offers. LoRA (Low-Rank Adaptation) leaves the original model unchanged and trains a small set of extra weights that sit alongside it.

The saving comes from replacing one large table of numbers with two thin ones. Take one attention layer in the U-Net, which has a table of 768 × 320 numbers:

| Approach | Numbers to train in this layer |
|---|---|
| Train the original table | 768 × 320 = 245,760 |
| Train two thin LoRA tables at rank 8 | 8 × (768 + 320) = 8,704 |

This is why the result here is a 6.1 MB file, not several gigabytes. A higher rank gives the LoRA more capacity, but makes the file larger.

### What is trained and what stays frozen

| Part | During training |
|---|---|
| Text encoder | Frozen |
| VAE | Frozen |
| U-Net | Frozen |
| LoRA weights on the U-Net's attention layers | Trained |

The attention layers are where the U-Net connects the image to the prompt, so a small change there can affect the style of the result. The second LoRA table starts at zero, which means that before training the LoRA has no effect at all, and the model behaves exactly like the original.

### Preparing the data

1. Download the chosen dataset and shuffle it, because its rows are sorted by species.
2. Keep 200 images with their captions for training, such as "a red geranium in the garden".
3. Set 6 more aside, so the image modes can be tried on images the model did not train on.
4. Save the training images to Colab's local disk, which is faster to read from than Google Drive.

### One training step

Each step teaches the LoRA a little, using one image and its caption:

```
image  → crop to 512×512, randomly flip → VAE compresses it to 64×64
caption → text encoder turns it into numbers
random noise, at a random strength → added to the compressed image
U-Net with LoRA → predicts the noise that was added, guided by the caption
compare predicted noise with the real noise → the difference is the loss
adjust only the LoRA weights to make that difference smaller
```

Because the noise strength is random, the model practises on images from nearly clean to almost pure static.

### Repeating it

The default run makes 400 steps over 200 images, so each image is seen about twice. Only one image is processed per step, and the learning rate gradually falls to zero, so the changes become smaller toward the end.

### The settings

| Setting | Value | What it controls |
|---|---|---|
| `NUM_IMAGES` | 200 | How many photos to learn from |
| `MAX_TRAIN_STEPS` | 400 | How long to train: more steps usually give a stronger effect |
| `LORA_RANK` | 8 | How much the LoRA can learn: a higher rank gives a larger file |
| `LEARNING_RATE` | 0.0001 | How large each adjustment is |
| Resolution | 512 | The image size the model was built for |
| Mixed precision | fp16 | Frozen parts use lower precision to save GPU memory, while the LoRA stays at full precision |

Three choices keep the run short: no sample images during training, no intermediate checkpoints, and images read from the local disk.

## 🚀 3. Training in Colab on a T4 GPU

Training runs in Google Colab, which offers a T4 GPU on its free tier.

On it, the LoRA trains in 2 minutes 45 seconds, and the whole notebook, from installing the libraries to trying all three modes, runs in about 8 minutes.

### Running the notebook

1. In [Google Colab](https://colab.research.google.com), choose *File → Upload notebook* and select `diffusion_model_finetuning.ipynb`.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. In the ⚙️ Settings cell, choose `flowers` or `birds`, and change any other settings as needed.
4. Choose *Runtime → Run all*.
5. When asked, allow Google Drive access, using the same Google account as Colab and ticking every permission.

Keep the tab open while it runs, as Colab can disconnect an idle session.

### What each part does

These times are from one full run with the flowers dataset and the default settings. They include downloading the models, and will vary between sessions.

| Cell | What it does | Time |
|---|---|---|
| 📦 Install | Installs the libraries and downloads the training script | 10 seconds |
| 🔧 Setup | Checks the GPU, connects Google Drive and creates folders | 36 seconds, including the Drive permission step |
| 📚 Prepare | Downloads the dataset and saves the images and captions | 1 minute |
| 🚀 Train | Downloads Stable Diffusion and trains the LoRA | 4.5 minutes, of which training is 2 minutes 45 seconds |
| 💾 Save | Checks the weights and copies them to Drive | Under a second |
| 🖌️ Load | Loads Stable Diffusion with the LoRA | 24 seconds |
| ✍️ text2img | Draws three prompts with both models | 31 seconds |
| 🔁 img2img | Changes one image at three strengths | 9 seconds |
| 💬 img2text | Downloads BLIP and captions three images | 20 seconds |
| 🔗 All three | Runs the three modes one after another | 9 seconds |

The whole notebook took about 8 minutes.

### Reading the training output

While training runs, the output shows a progress line such as:

```
Steps: 100% 400/400 [02:45<00:00, 2.42it/s, lr=0, step_loss=0.00791]
```

| Part | Meaning |
|---|---|
| `400/400` | Steps finished, out of the total |
| `02:45<00:00` | Time taken, and the estimated time left |
| `2.42it/s` | Training speed in steps per second |
| `lr=0` | The current learning rate, which reaches zero by design at the last step |
| `step_loss` | The error on that one step. It jumps around with the random noise, so a single value does not show how good the model is |

**The loss curve.**

![The loss at each of the 400 fine-tuning steps, jumping between 0.0025 and 0.95, with a 25-step average that stays between 0.085 and 0.34 and ends at 0.152.](images/loss_curve_lora.svg)

A rerun of the notebook on a Kaggle GPU, with the same settings and seed, logged the loss at every step. Its last step matches the run above exactly, at 0.00791.

- 🎲 Each step's loss jumps between 0.0025 and 0.95, because each step adds a random amount of noise to a training photo, and some amounts are much harder to undo than others.
- 📏 The average of 25 steps stays between 0.085 and 0.34, and ends at 0.152.
- 🌸 Stable Diffusion already removes noise well, so the loss starts low and stays low: the LoRA keeps that skill while it shifts the style toward the training photos. That change shows in the images below.

### The result

The training produces a 6.1 MB file, `pytorch_lora_weights.safetensors`. It is copied to `MyDrive/diffusion_finetuning` in Google Drive, with the generated images in an `outputs` folder beside it.

![The same prompt and seed from the base model and the fine-tuned model](images/passion_flower_base_vs_finetuned.png)

*AI-generated images: the base model (left) and the fine-tuned model (right), from the same prompt and seed.*

The effect varies by prompt. The passion flower above moves from a saturated, artificial look to something closer to a garden photo, which is the clearest of the three comparisons. The rose and sunflower change only slightly. Stable Diffusion already knows flowers well, so a short LoRA run shifts its style and does not teach it a new subject.

### Troubleshooting

| What appears | What it means |
|---|---|
| `No GPU found` | The T4 is not selected: repeat step 2 and run again |
| `Google Drive not mounted` | Drive refused the connection. The run continues, but nothing is backed up, so download the weights from Colab's Files panel at `/content/diffusion_finetuning/lora/` before closing |
| Colab says no GPU is available | The free tier is busy or the account's usage limit was reached: try again later |
| The effect is too subtle | Raise `MAX_TRAIN_STEPS`, for example to 1000 (about 7 minutes of training), or `LORA_RANK`, for example to 16 |

## 🔬 4. Diffusion from scratch

### The goal

Part 1 adapts a model that already knows how to draw. Part 2 starts from a model that knows nothing, with random weights, and trains it, so every part of a diffusion model can be seen working. To make that possible in minutes on a free GPU, the images are tiny: Fashion-MNIST, 28×28 grayscale pictures of clothing in 10 categories.

### In brief: how the model learns Fashion-MNIST

The model starts with random weights. Again and again, it gets a clothing picture with noise mixed in, plus the prompt's
numbers from CLIP, and guesses the noise. Each miss nudges the weights a little. After about 9,400 steps it can start from
pure noise and remove it until a piece of clothing appears.

Mixing in noise, from the notebook:

```python
def add_noise(clean, t, noise):
    a = alpha_bars[t].view(-1, 1, 1, 1)                # how much of the clean image survives at level t
    return a.sqrt() * clean + (1 - a).sqrt() * noise
```

One training step, slightly shortened:

```python
t = torch.randint(0, TIMESTEPS, (len(idx),), device=DEVICE)   # a random noise level for each image
noise = torch.randn_like(clean)
loss = F.mse_loss(model(add_noise(clean, t, noise), t, text, use_prompt), noise)   # how far off the guess was
```

Drawing, from `scratch_model.py`: at each step the model guesses the noise with and without the prompt, then leans toward
the prompt:

```python
noise = without_prompt + guidance * (with_prompt - without_prompt)
```

This model does text to image, such as "a white running shoe" → eight new shoes. In the app, image to text and image to
image use fine-tuned Stable Diffusion and BLIP.

### What is built here and what is reused

| Part | Built here or reused |
|---|---|
| Noise schedule | Built here |
| U-Net, about 2.9 million numbers | Built here, and trained from random weights |
| Sampler, with guidance | Built here |
| Text encoder (CLIP) | Reused from OpenAI, and frozen |

The U-Net is about 300 times smaller than Stable Diffusion's, which has about 860 million numbers.

### Turning prompts into numbers

CLIP turns each prompt into 512 numbers. Each category has a few words and six sentence patterns, which make 150 training prompts, such as "a picture of a jumper" for a pullover. Each training image is paired with a random wording of its category, so the model learns to accept different phrasing.

The test prompts, such as "a white running shoe", use wordings that never appear in training, so the results show whether the model copes with new phrasing.

### The noise schedule

There are 1,000 noise levels, from almost clean to pure noise. Any level can be reached in one step, by mixing the clean image and random noise in proportions set by the schedule. This is what makes training fast: there is no need to add noise a little at a time.

### The U-Net

The U-Net shrinks the image from 28×28 to 14×14 to 7×7 and back, with shortcuts between matching sizes so fine detail is not lost. At 7×7, an attention layer lets every part of the image affect every other part. The noise level and the prompt are added into every block, which is how they steer the result.

### One training step

```
128 images → a random noise level for each → add that much noise
each image's category → a random wording → CLIP's numbers (or "no prompt" for one image in ten)
U-Net → predicts the noise from the noisy image, the noise level and the prompt
compare predicted noise with the real noise → the difference is the loss
adjust all of the U-Net's weights to make that difference smaller
```

The default run makes 20 passes over the 60,000 training images, about 9,400 steps. The images without a prompt teach the model to draw without one, which guidance needs.

A smoothed copy of the weights (an exponential moving average) is kept alongside the model and used for drawing, because it gives cleaner images than the weights at any single step.

### Drawing an image

The sampler starts from pure noise and removes it in 50 steps, using a method called DDIM, which skips most of the 1,000 levels. At each step it predicts the noise twice, with and without the prompt, and moves further in the prompt's direction. This is classifier-free guidance, the same idea as in Stable Diffusion. Its default here is 3.0. In the full run, guidance 0 drew random clothing for the prompt "an elegant evening dress", 1 drew mostly dresses, and 3 and 7 drew dresses every time, with 7 looking much like 3.

### Checking that the text works

A separate small classifier is trained on the real images. It then judges what each generated image shows, and the notebook reports how often that matches the prompt. The same is measured with guidance 0, where the prompt is ignored, so matches are down to chance, about 10%. The gap between the two shows how much the text steers the model.

The classifier is not perfect on real images either, and the notebook prints its accuracy for comparison. In the full run:

| Measure | Result |
|---|---|
| Generated images matching their prompt, with guidance 3.0 | 98% on average, from 85% to 100% per prompt |
| The same with guidance 0 | 11% |
| Classifier accuracy on real test images | 88.8% |

The match rate is higher than the classifier's accuracy on real images, most likely because the generated images are clear, typical examples of each category, while the real test set includes harder cases. The weakest prompt was "a collared shirt", at 85%, as shirts look similar to T-shirts, pullovers and coats at this size.

### Recognizing prompts it does not know

The notebook compares each prompt's numbers with the average for each category. A prompt is drawn only if it is close enough to one of them, with the threshold set halfway between the weakest new wording and the strongest off-topic prompt.

In the quick check, the weakest new wording, "an elegant evening dress", scored 0.878, and "a cat" scored 0.854, with the threshold at 0.866. These scores come from CLIP alone, so they do not depend on training. The gap is small, so the check works for clear cases such as "a cat", but prompts near the threshold can be misjudged either way.

### Training in Colab

1. Upload `diffusion_from_scratch/text_to_image_diffusion_from_scratch.ipynb` to Colab, and choose *Runtime → Change runtime type → T4 GPU*.
2. For a first test, tick `QUICK_CHECK` in the ⚙️ Settings cell, and choose *Runtime → Run all*. It trains for one short epoch, so every cell runs in a few minutes, but the images stay noisy.
3. Untick `QUICK_CHECK`, and choose *Runtime → Run all* again for the full run.

On a T4, the quick check ran without errors, and the full run took about 12 minutes in total, of which training took 9.5 minutes at about 16 steps per second. The first epoch is slower while the GPU warms up. After every epoch, the training cell prints the speed and the time left. The trained model, `diffusion_from_scratch.pt`, is about 11 MB and is copied to `MyDrive/diffusion_from_scratch` in Google Drive.

**The loss curve.**

![Training loss per epoch for the from-scratch model: 0.1738 after the first epoch, 0.0543 after the second, then a slow decline to 0.0373 after epoch 20.](images/loss_curve_from_scratch.svg)

The loss is how far the predicted noise is from the real noise, averaged over each epoch. Lower means the model removes noise more accurately.

- 📉 Most of the drop comes early: the loss falls from 0.1738 to 0.0543 in the first two epochs.
- 🐢 After that it improves slowly, to 0.0373 at epoch 20.
- 🎲 The loss cannot reach zero: at the lowest noise levels the added noise is very faint, and its exact pattern is hard to tell apart from fine detail in the image.

The fine-tuning curve is in section 3.

### How this differs from other Fashion-MNIST examples

Small diffusion models on MNIST and Fashion-MNIST are a common learning exercise, and many public examples train one with category numbers and guidance. Part 2 follows the same published methods, and adds:

- prompts in words through CLIP, with several wordings per category
- a test on wordings never used in training
- a match score against a "prompt ignored" baseline
- a check that declines prompts outside the categories
- the model's use in an app

## 🖥️ 5. Using the application and inferencing

Inference means using a model that has already been trained. No training happens in the app: it loads the trained models and uses them to produce results. The sidebar's **Model** choice switches between fine-tuned Stable Diffusion, with its three modes, and the from-scratch model, which offers text to image only. The app uses the DPM-Solver++ scheduler, which gives cleaner images at low step counts, so its images differ slightly from the notebook's, even with the same seed.

### Setting it up

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Download the trained models from Google Drive, and save them in the repo:

   | From Google Drive | Save as |
   |---|---|
   | `MyDrive/diffusion_finetuning/pytorch_lora_weights.safetensors` | `weights/pytorch_lora_weights.safetensors` |
   | `MyDrive/diffusion_from_scratch/diffusion_from_scratch.pt` | `weights/diffusion_from_scratch.pt` |

3. Start the app:
   ```
   streamlit run app.py
   ```

The weights are not included in this repo, so they come from the training runs in sections 3 and 4. Without the first file, the app shows a notice and uses the base Stable Diffusion model. Without the second, the from-scratch model cannot be used. The first use downloads about 4 GB for Stable Diffusion, about 1 GB for BLIP and about 600 MB for CLIP.

A GPU is recommended, because image generation is far slower without one:

| Task | T4 GPU | 8-thread laptop CPU |
|---|---|---|
| One image at 25 steps | About 5 seconds | About 9 minutes |
| One image at 10 steps | Not measured | About 3–4 minutes |
| One caption | Not measured | About 5 seconds |
| Eight from-scratch images at 50 steps | Under a second, after about 35 seconds to load the model and CLIP the first time | About 4 seconds, after about 40 seconds to load them the first time |

### Choosing a mode

| Mode | Choose an input | Button | Result |
|---|---|---|---|
| Text to image | A sample prompt, or a new one | Generate image | An image to view and download |
| Image to text | A sample image, or an uploaded one | Describe image | A caption |
| Image to image | An image, a prompt and a strength | Change image | An image to view and download |
| From scratch: text to image | A sample prompt, or a new one | Generate images | A grid of 28×28 images, enlarged, to view and download. A prompt outside the 10 categories is reported instead of drawn |

![The app in text-to-image mode: the sidebar settings, the prompt "a close up of a purple passion flower" and the generated passion flower](images/app_text_to_image.png)

*Text to image with the fine-tuned model, the first sample prompt and the default settings on a laptop CPU: 10 steps, guidance 7.5 and seed 1337. The flower is the model's actual output, an AI-generated image.*

![The app in image-to-text mode: the passion flower sample and its caption](images/app_image_to_text.png)

*Image to text: BLIP describes the passion flower sample from `samples/images/` as "a purple flower with green leaves in the background".*

![The app in image-to-image mode: the passion flower sample, the prompt "a watercolor painting of a flower", strength 0.6 and the changed flower](images/app_image_to_image.png)

*Image to image with the passion flower sample, the prompt "a watercolor painting of a flower", strength 0.6 and the default settings on a laptop CPU: 10 steps, guidance 7.5 and seed 1337. The result keeps the flower's shape and colors and gives it a softer, painted look. It is the model's actual output, an AI-generated image.*

<p align="center"><img src="images/app_from_scratch.png" width="760" alt="The app with the from-scratch model: the prompt &quot;a short-sleeved t-shirt&quot;, the closest category and eight generated T-shirts"></p>

*The from-scratch model with the first sample prompt, "a short-sleeved t-shirt", and the default settings: 50 steps, guidance 3.0 and seed 1337. The prompt matches the T-shirt/top category with a similarity of 0.915, and all eight images are T-shirts.*

### How text and images meet

All three modes turn text and images into numbers, then let one set of numbers steer the other.

- ✍️ **Text to image:** CLIP's text encoder turns the prompt into 77 rows of 768 numbers, one row for each word piece. At every noise-removal step, cross-attention layers inside the U-Net let each spot of the image look at those rows and take in the words that matter there, so "purple" can steer the petals and "garden" the background. The LoRA's small corrections sit in these attention layers, which is how the fine-tuning changes the look.
- 🔁 **Image to image:** the VAE first compresses the given image into a 64×64×4 block of numbers. Noise is added, and the same steps as text to image remove it, so the result keeps much of the image's layout, depending on the strength, and takes on the prompt.
- 💬 **Image to text:** BLIP works the other way round. Its image encoder turns the picture into numbers for each small patch, and its text decoder writes the caption one word piece at a time, looking back at the patches through cross-attention before each one.

What the Stable Diffusion pipeline does inside, in simplified form:

```python
# Text → numbers: CLIP turns the prompt into 77 rows of 768 numbers
tokens = pipe.tokenizer(prompt, padding="max_length", max_length=77, return_tensors="pt")
text_numbers = pipe.text_encoder(tokens.input_ids)[0]                 # (1, 77, 768)

# Image → numbers (image to image only): the VAE compresses 512×512×3 to 64×64×4
latent = pipe.vae.encode(image).latent_dist.sample() * pipe.vae.config.scaling_factor

# Where they meet: every U-Net step reads the prompt's numbers through cross-attention
noise_guess = pipe.unet(noisy_latent, t, encoder_hidden_states=text_numbers).sample
```

And image to text, from `app.py`:

```python
inputs = processor(images=image, return_tensors="pt")                 # the picture as numbers
output = captioner.generate(**inputs, max_new_tokens=30)              # word pieces, one at a time
caption = processor.decode(output[0], skip_special_tokens=True)       # back to readable text
```

These models learned which numbers go together from very large collections of images with captions. That is what lets a prompt steer a picture, and a picture lead to a caption.

### a. Text to image (text2img)

A prompt goes in, and the model draws a new image. This mode uses the fine-tuned LoRA.

![Text to image: the text encoder turns the prompt into numbers, the seed picks a 64×64 block of pure noise, the U-Net with LoRA removes part of the noise over 25 steps, or 10 on a CPU, and the VAE expands the result into a 512×512 image](images/mode_text_to_image.svg)

1. The text encoder turns the prompt into numbers.
2. A 64×64 block of pure noise is created from the seed.
3. The U-Net and LoRA predict the noise and remove part of it. This repeats for 25 steps by default.
4. The VAE expands the result into a 512×512 image.

At each step the model makes two predictions, one with the prompt and one without, and moves further in the direction of the prompt. The guidance scale, 7.5 by default, sets how far. Higher values follow the prompt more closely, but can look less natural.

The same seed starts from the same noise, which is what makes a fair comparison between the base and fine-tuned models possible. On the T4, repeating a run with the same seed gave nearly identical images, though not an exact match pixel for pixel.

### b. Image to text (img2text)

An image goes in, and a model describes it in words. This mode does not use Stable Diffusion or the LoRA.

![Image to text: inside BLIP, the image encoder turns the passion flower sample into numbers and the text decoder writes the caption "a purple flower with green leaves in the background" one word at a time](images/mode_image_to_text.svg)

A diffusion model turns text into images and does not work in the other direction, so this mode uses BLIP, a separate model trained to describe images. BLIP is used as published and is not fine-tuned here.

1. An image encoder inside BLIP turns the picture into numbers.
2. A text decoder writes a caption one word at a time, up to a set limit.

Its captions are usually accurate but general: for example, "a yellow flower in the garden" for a black-eyed Susan. It describes what it sees, but does not always name the species.

### c. Image to image (img2img)

An image and a prompt go in, and the model produces a changed version. This mode uses the fine-tuned LoRA.

![Image to image: the VAE crops the image to 512×512 and compresses it, noise is added with strength 0.6, and the U-Net with LoRA removes it in 15 of 25 steps, guided by the prompt "a watercolor painting of a flower", before the VAE expands the new image](images/mode_image_to_image.svg)

It works like text to image, except that it starts from the given image and not from pure noise:

1. The image is cropped to a 512×512 square, and the VAE compresses it.
2. Noise is added, and the strength setting decides how much.
3. The U-Net and LoRA remove the noise, guided by the prompt.
4. The VAE expands the result back into an image.

Strength decides how much of the original survives, and also how many steps run. With 25 steps and a strength of 0.6, the model runs 15 steps.

| Strength | Result |
|---|---|
| Low, such as 0.3 | Stays close to the original, with the prompt's style on top |
| Middle, such as 0.5 | Keeps the arrangement, with visible changes |
| High, such as 0.75 | Follows the prompt more freely, and details of the original are lost |

### Sample inputs

The `samples` folder holds sample prompts and images, so the app can be tried straight away. They appear in the app's lists, next to the options to write new text or upload an image.

| Path | Contents |
|---|---|
| `samples/images/` | Passion flower, pink water lily, red rose, small blue bird, sunflower field and white daisies |
| `samples/text2img_prompts.txt` | Prompts for text to image |
| `samples/img2img_prompts.txt` | Prompts for image to image |
| `samples/from_scratch_prompts.txt` | Prompts for the from-scratch model, ending with "a cat" to show a prompt it declines |

The images in `samples/images/` are AI-generated: they were created with Stable Diffusion 1.5 and the LoRA trained here, and are not photographs. Uploaded images can be PNG, JPG or WebP, and are cropped to a square for image to image.

### The settings

These are in the sidebar. For Stable Diffusion:

| Setting | Default | What it changes |
|---|---|---|
| Inference steps | 25 with a GPU, 10 on a CPU | More steps can add detail, but take longer |
| Guidance scale | 7.5 | How closely the image follows the prompt |
| Seed | 1337 | The starting noise: keep it the same to compare results, or change it for a different image |
| Also draw with the base model | On with a GPU, off on a CPU | Draws a second image from the same seed for comparison, which doubles the time |

For the from-scratch model:

| Setting | Default | What it changes |
|---|---|---|
| Sampling steps | 50 | More steps can add detail, but take longer |
| Guidance scale | 3.0 | How closely the images follow the prompt: 0 ignores it |
| Seed | 1337 | The starting noise |
| Number of images | 8 | How many images to draw for the prompt |

🎲 **About the seed.** Every image starts as random noise, and the seed is the number that picks that noise. The same prompt, settings and seed give the same image again, so changing one setting at a time shows exactly what that setting does. A new seed gives a new image for the same prompt. Image to image uses the seed too, for the noise it adds to the starting image. Image to text has no seed, as it writes the same caption for the same image every time.

The sidebar also shows the device in use, and whether each model's weights were found.

### Troubleshooting

| What appears | What to do |
|---|---|
| "Fine-tuned weights not found" | Check the file is saved as `weights/pytorch_lora_weights.safetensors` |
| "From-scratch weights not found" | Check the file is saved as `weights/diffusion_from_scratch.pt` |
| Images take several minutes | This is expected on a CPU, which the sidebar will show. Lower the inference steps, or use a GPU |
| `Found an incompatible version of torchao` | Run `pip uninstall torchao`: the app does not use it, and PEFT will not run with an old version |

### Responsible use

The app is built with safety in mind. It runs privately on the computer it is started on, as set in `.streamlit/config.toml`, it accepts uploads of up to 10 MB, and every model is loaded in a secure way that cannot run hidden code.

For private use, Stable Diffusion runs without its optional safety checker. The model's [CreativeML OpenRAIL-M license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) describes how it may be used, and generated images are best shared with an AI-generated label.

## 📖 Glossary

- **Noise level:** how much of an image is covered by noise, from 0 (clean) to 999 (pure noise) in part 2.
- **Latent:** the compressed 64×64 version of an image that Stable Diffusion works on, made and expanded back by the VAE.
- **U-Net:** the network that predicts the noise. It shrinks the image step by step and grows it back, with direct links between steps of the same size.
- **LoRA:** a small set of extra weights added to a frozen model. Fine-tuning trains only them.
- **Rank:** the size of a LoRA. A higher rank trains more weights.
- **Guidance scale:** how strongly drawing moves toward the prompt and away from the prompt-free guess.
- **DDIM:** a drawing method that removes the noise in 50 steps instead of 1,000.
- **EMA:** an exponential moving average, a copy of the weights that follows the trained weights slowly and smoothly.
- **Seed:** the number that picks the starting noise. The same seed and settings give the same image again.
- **Epoch:** one pass over all training images.

## 📜 References

The models, the datasets, the training script and the libraries, with their licenses, and the papers behind the methods are listed in [REFERENCES.md](REFERENCES.md).
