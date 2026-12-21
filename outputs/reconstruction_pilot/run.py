"""Render the three matched conditions for the six-image pilot."""
import json
from pathlib import Path
import time

import torch
from diffusers import AutoPipelineForText2Image

directory = Path(__file__).resolve().parent
cases = json.loads((directory / "prompts.json").read_text())
model = "stabilityai/sdxl-turbo"
started = time.monotonic()
pipe = AutoPipelineForText2Image.from_pretrained(
    model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
).to("cuda:0")
pipe.set_progress_bar_config(disable=True)
print(f"Loaded after {time.monotonic() - started:.1f}s", flush=True)
for case in cases:
    for seed in (42, 123):
        for condition, addition in (("base", ""), ("fact", case["fact"]), ("control", case["control"])):
            path = directory / f"{case['id']}_{seed}_{condition}.png"
            if path.exists():
                continue
            prompt = " ".join(part for part in (case["base"], addition) if part)
            for tokenizer in (pipe.tokenizer, pipe.tokenizer_2):
                assert len(tokenizer(prompt).input_ids) <= tokenizer.model_max_length
            image = pipe(
                prompt=prompt, height=512, width=512, guidance_scale=0.0,
                num_inference_steps=4, generator=torch.Generator(device="cuda:0").manual_seed(seed),
            ).images[0]
            image.save(path)
    print(f"{case['id']} complete at {time.monotonic() - started:.1f}s", flush=True)
