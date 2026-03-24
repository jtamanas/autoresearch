# CUDA Baseline — Master Branch (Multi-Block Transformer)

**Branch:** `master` @ `057f901`
**Date:** 2026-03-24
**Hardware:** NVIDIA H100 80GB HBM3 (RunPod, $2.69/hr)

## Architecture

Standard multi-block transformer with:
- 8 stacked layers (`n_layer=8`)
- Value embeddings (alternating layers, ResFormer-style)
- Residual lambdas (`resid_lambdas`, `x0_lambdas`)
- Sliding window attention (SSSL pattern)
- Flash Attention 3

## Configuration

| Parameter | Value |
|---|---|
| Backend | CUDA (`experiment/cuda/`) |
| Depth | 8 |
| Model dim | 512 |
| Heads | 4 (head_dim=128) |
| Parameters | 50.3M |
| Sequence length | 2048 |
| Device batch size | 32 |
| Total batch size | 524,288 (2^19) |
| Grad accum steps | 8 |
| Time budget | 300s |
| Vocab size | 8,192 |

### Hyperparameters

| Parameter | Value |
|---|---|
| Aspect ratio | 64 |
| Head dim | 128 |
| Window pattern | SSSL |
| Embedding LR | 0.6 |
| Unembedding LR | 0.004 |
| Matrix LR | 0.04 |
| Scalar LR | 0.5 |
| Weight decay | 0.2 |
| Adam betas | (0.8, 0.95) |
| Warmup ratio | 0.0 |
| Warmdown ratio | 0.5 |

## Results

| Metric | Value |
|---|---|
| **val_bpb** | **1.060042** |
| Training time | 300.0s |
| Total time (incl. compile + eval) | 425.8s |
| Steps completed | 421 |
| Tokens processed | 220.7M |
| Throughput | ~710K tok/sec |
| MFU | 17.35% |
| Peak VRAM | 11,749 MB |

## Training Curve

```
step 000  loss 9.01  lrm 1.00
step 050  loss 4.77  lrm 1.00
step 100  loss 3.78  lrm 1.00
step 150  loss 3.44  lrm 1.00
step 200  loss 3.29  lrm 1.00  (warmdown begins ~step 210)
step 250  loss 3.15  lrm 0.80
step 300  loss 3.07  lrm 0.57
step 350  loss 3.04  lrm 0.34
step 400  loss 3.02  lrm 0.10
step 421  loss 3.01  lrm 0.00
```

## Notes

- Data: 1 training shard + 1 validation shard from climbmix-400b-shuffle
- Tokenizer: BPE with vocab_size=8192
- Eval: 40 * 524,288 tokens on validation set, BPB metric
- `torch.compile` with `dynamic=False`, bf16 autocast
- First step takes ~46s for compilation, steady state ~750ms/step
- 50.3M params is large for this setup — 16.8M are value embeddings alone
