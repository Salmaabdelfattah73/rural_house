# egrfhouse: Egyptian Rural House LoRA

A LoRA for **Stable Diffusion XL** that generates images in the style of Egyptian village houses: mud-brick walls, narrow dirt alleys, simple interiors and rural life.

Trigger word: **`egrfhouse`**

## Project goal
Fine-tune an image model on a small custom dataset, then test it with five fixed prompts set in 1990s rural Egypt.

## Repository contents
| Path | Description |
|---|---|
| `egrfhouse_train.ipynb` | Training and generation notebook for Google Colab |
| `model/pytorch_lora_weights.safetensors` | Trained LoRA weights (about 23 MB) |
| `results/` | One image for each of the five prompts |
| `comparison.jpg` | Generated images next to similar training photos |

## Pipeline
1. **Collect** photos of rural houses (exteriors, streets, interiors, ovens, elderly men).
2. **Clean** the set: remove watermarked, duplicated, very small, unrelated or apparently AI-generated images.
3. **Caption** every image in a `.txt` file that starts with the trigger word.
4. **Train** the LoRA on SDXL.
5. **Generate** images with the fixed prompts and evaluate them.

## Dataset
20 images, each with a matching caption:

```
01.jpg
01.txt  ->  egrfhouse, mud-brick houses among tall palm trees in an Egyptian village, hazy sky, daytime
```

The photos were collected from the web and their licences were not verified, so the dataset is not distributed here. `comparison.jpg` shows some of them for evaluation only.

## Training settings
| Setting | Value |
|---|---|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| VAE | `madebyollin/sdxl-vae-fp16-fix` |
| Script | diffusers 0.43.0, `train_dreambooth_lora_sdxl.py` |
| Resolution | 1024 |
| Batch size | 1 |
| Steps | 1000 (50 epochs) |
| Learning rate | 1e-4, constant |
| Optimizer | 8-bit Adam |
| Precision | fp16, gradient checkpointing |
| Checkpoints | every 250 steps |
| Seed | 42 |
| Hardware | Colab T4 GPU, about 55 minutes of training |

## How to reproduce
1. Open `egrfhouse_train.ipynb` in Google Colab and select a **T4 GPU**.
2. Prepare a zip of your images and captions (same names, as above).
3. Run the cells in order, upload the zip and connect Google Drive.
4. The LoRA and images are saved in `egrfhouse_lora` on Drive.

## How to use the LoRA
```python
import torch
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.load_lora_weights("model")

image = pipe("egrfhouse, narrow dirt street between village houses in Egypt, 1990s",
             num_inference_steps=30).images[0]
image.save("street.png")
```

## Results
Generated with seed 42 and 30 steps.

### 1. Exterior
`egrfhouse, exterior of a rural house in an Egyptian village, 1990s, daytime`

<img src="results/1.png" width="450">

### 2. Street
`egrfhouse, narrow dirt street between village houses in Egypt, 1990s`

<img src="results/2.png" width="450">

### 3. Living room
`egrfhouse, interior living room of an Egyptian village house, 1990s`

<img src="results/3.png" width="450">

### 4. Farmer
`egrfhouse, an elderly farmer sitting in front of his house, Egypt, 1990s`

<img src="results/4.png" width="450">

### 5. Sunset
`egrfhouse, village house at sunset next to green fields, Egypt, 1990s`

<img src="results/5.png" width="450">

## Evaluation
| Prompt | Rating | Notes |
|---|---|---|
| Exterior | Very good | Convincing mud-brick walls and wooden door |
| Street | Very good | Best result |
| Living room | Good | Missing colorful fabrics and cushions |
| Farmer | Fair | Does not look very elderly |
| Sunset | Weak | No clear sunset |

## Limitations
- Washed-out pinkish colors.
- Soft detail, probably because many training images are small.
- Small dataset (20 images) with mixed regions and time periods.

## Future work
- Use more high-resolution photos, especially interiors.
- Try different LoRA strengths (0.6 to 0.8) and negative prompts.
- Balance the dataset across regions and keep one time period.
