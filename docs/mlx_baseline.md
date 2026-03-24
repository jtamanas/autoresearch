# MLX Baseline (Apple Silicon)

**Commit:** `b164ee1` (Implement multi-backend refactor: CUDA + MLX under experiment/)
**Date:** 2026-03-23
**Hardware:** Apple Silicon (M-series), 10.9 GB peak VRAM

## Configuration

| Parameter | Value |
|---|---|
| Backend | MLX (`experiment/mlx/`) |
| Depth | 4 |
| Parameters | 11.5M |
| Sequence length | 2048 |
| Device batch size | 16 |
| Total batch size | 65,536 (2^16) |
| Grad accum steps | 2 |
| Time budget | 300s |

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
| **val_bpb** | **2.629765** |
| Training time | 303.2s |
| Total time (incl. compile + eval) | 889.9s |
| Steps completed | 51 |
| Tokens processed | 3.3M |
| Peak throughput | ~17k tok/sec |
| Steady-state throughput | ~10-12k tok/sec |
| Peak VRAM | 10,869 MB |
| Training loss (final) | 7.37 |

## Training Curve

```
step 00  loss 9.01  lrm 1.00
step 10  loss 7.71  lrm 1.00
step 20  loss 7.48  lrm 1.00
step 25  loss 7.44  lrm 0.99  (warmdown begins)
step 30  loss 7.41  lrm 0.80
step 40  loss 7.39  lrm 0.42
step 50  loss 7.37  lrm 0.02
```

## Notes

- Data: 8 training shards + 1 validation shard from climbmix-400b-shuffle
- Tokenizer: BPE with vocab_size=8192 + 4 special tokens
- Eval: 40 * 524,288 tokens on validation set, BPB metric
- Compilation adds ~5s overhead on first step
- Throughput drops ~40% during warmdown phase (likely due to system thermal throttling over the 5-minute run)
- FINAL_EVAL_BATCH_SIZE reduced to 16 from 256 to fit in Metal buffer limits
