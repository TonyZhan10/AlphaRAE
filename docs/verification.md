# Reconstruction verification

## Full-M at 256 × 256

We compared the K7 and K23 ImageNet and General releases against their original EMA checkpoints on an NVIDIA A800. On the [procedural RGBA example](../examples/rgba.png), each model reproduced the reference latent and decoded image exactly under BF16 mixed precision. The CLI also writes the predicted alpha channel as a grayscale image.

The [model manifest](../configs/v2/codecs.json) records the SHA-256 checksum of each adapter and its matching RGB assets. The CLI checks these before loading the model.

## Original K7 at 256 × 256

The 50,000-step V1 checkpoint contains 842 state tensors. The exported tensors match the original checkpoint. The procedural test asset produced identical pixels and PNG bytes with the original and exported models.

The original K7 training check used eight A800 GPUs, with one example per GPU. It verified RGB initialization, finite gradients, optimizer and random-state restoration, online validation and a checkpoint export after Step 3.
