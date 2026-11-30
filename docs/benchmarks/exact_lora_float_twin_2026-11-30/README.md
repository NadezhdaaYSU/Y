# The float twin of the exact LoRA fine-tune, 2026-11-30

## What was asked

`exact_lora_2026-11-22` fine-tuned Qwen2.5-0.5B-Instruct with exact
training on two-digit multiplication: 276 of 600 held-out problems right at
step 0, 463 at step 400. That shows the exact fine-tune learns. How much
accuracy does the exact rule cost it? This is the same run in float.

## What was run

`float_twin.py`: the same run as `tools/exact_lora_sft.py --steps 400
--eval-every 20` (the H100 record, `../exact_lora_2026-11-22/h100/h100_sft400.json`),
except for the arithmetic:

- The same task, the same 600 held-out problems, the same training batches
  (`exact_lora_sft.make_batch`, seeded on the host). The count of labelled
  tokens is the exact record's at every one of the 400 steps.
- Adapters on the same five projections of all 24 layers. The exact model
  merges q, k and v into one projection, so here q, k and v share one A
  and one B (rows q, k, v), as there: 8,110,080 weights.
- The same initial values: drawn as `lora.attach` draws them, and checked
  against the exact record's digest of them (`46d5ebab8e5370de`) before
  training.
- r = 16, alpha = 16 (scale 1), the mean cross-entropy over the labelled
  tokens, Adam at lr 3e-4 (betas 0.9 and 0.999, eps 1e-8), batch 64, 400 steps.
- The same evaluation every 20 steps: greedy, 6 new tokens, left padding,
  batches of 100, the same scoring (`y_lang.exact.greedy`'s loop and
  `exact_lora_sft.evaluate`'s rules, copied, without the exact checks).
- The model: stock Hugging Face Qwen2.5-0.5B-Instruct, revision
  `7ae557604adf67be50417f59c2c2f167def9a775` (the exact record's), weights,
  activations, adapters and Adam in float32, eager PyTorch. The script
  imports no Y code, since `y_lang.exact` changes transformers' attention
  when it converts a model.

Two arms, Python 3.14.10, torch 2.13.0+cu130, transformers 5.15.0:

- `float32_cpu.json`, `float32_cpu.log` (run 2026-11-30): `--dtype float32`
  on the CPU (AMD Ryzen 9 9950X, 8 threads; the GPU was busy), 5.2 s a
  step. Float32 on a CPU is the same arithmetic as float32 on a GPU with
  TF32 off, up to the order of its sums.
- `bf16_gpu.json`, `bf16_gpu.log` (run 2026-12-01): `--dtype bf16`, the
  usual mixed precision recipe (frozen weights in bfloat16, adapters and
  Adam in float32, the forward under bf16 autocast, the loss from float32
  logits), on the RTX 4070 Ti SUPER, 0.25 s a step.

## Results

Held-out problems right, of 600 (every right answer also ended the turn
cleanly, in all three runs):

| step | float32 | bf16 | exact | float32 - exact | bf16 - exact |
|---|---|---|---|---|---|
| 0 | 289 | 288 | 276 | 13 | 12 |
| 20 | 398 | 409 | 382 | 16 | 27 |
| 40 | 419 | 423 | 376 | 43 | 47 |
| 60 | 439 | 433 | 396 | 43 | 37 |
| 80 | 436 | 435 | 413 | 23 | 22 |
| 100 | 438 | 424 | 405 | 33 | 19 |
| 120 | 444 | 440 | 427 | 17 | 13 |
| 140 | 436 | 444 | 417 | 19 | 27 |
| 160 | 435 | 447 | 411 | 24 | 36 |
| 180 | 447 | 444 | 415 | 32 | 29 |
| 200 | 448 | 444 | 429 | 19 | 15 |
| 220 | 450 | 450 | 441 | 9 | 9 |
| 240 | 464 | 461 | 445 | 19 | 16 |
| 260 | 455 | 441 | 444 | 11 | -3 |
| 280 | 462 | 463 | 433 | 29 | 30 |
| 300 | 475 | 459 | 437 | 38 | 22 |
| 320 | 480 | 482 | 461 | 19 | 21 |
| 340 | 462 | 482 | 441 | 21 | 41 |
| 360 | 497 | 500 | 458 | 39 | 42 |
| 380 | 496 | 489 | 465 | 31 | 24 |
| 400 | 465 | 499 | 463 | 2 | 36 |

- float32 is ahead of exact at all 20 evaluations after step 0, by 2 to 43
  problems, 24.4 on average (4.1 points); over steps 220 to 400, 21.8
  (3.6 points). bf16 is ahead at 19 of 20, by -3 to 47, 25.5 on average
  (4.3 points); over steps 220 to 400, 23.8 (4.0 points).
- The two float arms agree with each other: bf16 less float32 is 1.2 on
  average over the same 20 evaluations (-16 to 34).
- Before training, float32 and bf16 are ahead by 13 and 12 (about 2
  points): the exact model's forward pass alone.
- So in this run the exact rule cost about 4 points of held-out accuracy,
  about half of it already in the base model and half added by training.
- One evaluation is noisy: float32 moved by up to 35 problems between
  neighbouring evaluations, and at step 400 alone float32 and exact nearly
  tie (465 against 463) while bf16 has 499. Read the averages, not one step.
- Training loss on the labelled tokens (each run's own p(target)): the
  mean of the first 10 steps is the same for float32 and exact (0.338 and
  0.337); the mean of the last 50 steps is 0.060 against 0.095. bf16's
  losses come from its bf16 forward (0.308 and 0.060) and are not compared.

## Not covered

- One seed each. The evaluations of one run are not independent of each
  other, so "ahead at 20 of 20" is not 20 independent tests.
- It does not separate the causes. The exact run differs in its int8
  forward pass (weights, activations, K/V), the straight-through gradient
  of that quantized model, its 12-bit gradients and its float64 Adam.
- One task (two-digit multiplication) and one model.
