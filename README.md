# egrfhouse: Egyptian Rural House LoRA

An SDXL LoRA trained on 20 photos of Egyptian village houses, interiors and people.

## Contents
- `egrfhouse_train.ipynb`: training and generation notebook (Google Colab, T4 GPU)
- `model/pytorch_lora_weights.safetensors`: trained LoRA
- `results/`: images from the five fixed prompts (seed 42, 30 steps)
- `comparison.jpg`: results next to training photos

## Training
SDXL base 1.0, 1000 steps, resolution 1024, learning rate 1e-4. Trigger word: `egrfhouse`.

## Prompts
1. egrfhouse, exterior of a rural house in an Egyptian village, 1990s, daytime
2. egrfhouse, narrow dirt street between village houses in Egypt, 1990s
3. egrfhouse, interior living room of an Egyptian village house, 1990s
4. egrfhouse, an elderly farmer sitting in front of his house, Egypt, 1990s
5. egrfhouse, village house at sunset next to green fields, Egypt, 1990s

## Known limitations
Washed-out pinkish colors, soft detail (small training images), weak sunset in prompt 5.

## Data
The training photos were collected from the web and are not included, as their licences were not verified.
