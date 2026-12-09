# q4e on two Titan Xp (sm_61)

This branch ports **q4e**, Scream-P100's engine for Qwen4-35B-A3B, from two Tesla P100 16 GB (sm_60, HBM2) to two
**Titan Xp 12 GB** (sm_61, GDDR5X): consumer Pascal cards that cost 200-250 € used. It is based on upstream commit
`fa7d3db` (8 Dec 2026). Everything else in the repository is upstream's, unchanged.

## Results

Machine: ASUS P9X79, Xeon E5-2697 v2 (2013, AVX only, no AVX2), 64 GB DDR3, 2 × Titan Xp on PCIe 3.0 x16 + x16 (P2P works),
NVIDIA driver 580, CUDA 12.9. Model: ggml-org's `Qwen4-35B-A3B-Q4_K_M.gguf` with its separate MTP file
(`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`). Same cards, same GGUF, other engines for comparison:

| engine (MTP drafting where it has it) | writing, median tokens/s | energy, J/token | reading a 17.7K prompt, tokens/s | coding test |
|---|---|---|---|---|
| llama.cpp b12974 | 45.2 | 6.9 | 1,150 | 21/24 in 196 s |
| llama.cpp b12974, MTP | 53.0 | 6.4 | 912 (20K context) | 20/24 in 126 s |
| Strata 0.2.29, MTP | 81.6 | 4.7 | 1,212 | 21/24 in 84 s |
| **q4e, this branch, MTP 3** | **121.3** | **3.1** | 842 | **21/24 in 69 s** |
| q4e, this branch, MTP 3, OpenUncensored's uncensored Q4_K_M with its own MTP file | 124.2 | 3.1 | 844 | 19/24 in 68 s |

Method, the same for every engine: Strata 0.2.29's `serve/server.py` (llama-server for llama.cpp), thinking off.
- Writing: median of six 400-token answers (111.6-128.3 tokens/s for q4e, 77 % of the drafts accepted; without drafting q4e
  writes 113 tokens/s, and the drafted answers are token for token the same).
- Energy: CPU package (RAPL) plus both cards (nvidia-smi) while writing: 382 W for q4e, 40 W idle with the model loaded.
- Reading: a 17,699-token prompt with a word hidden in it, found by every engine. On an 8K prompt q4e reads 857 tokens/s.
- Coding test: twelve Python exercises with unit tests, two rounds, temperature 0.2. q4e's three failures are the expression
  calculator (twice) and the date calculator, exercises the other engines miss too.

## What changed

All changes are in `engine-q4e/` and marked `titan` in the comments.

1. **Build for sm_61**: `ARCH=sm_61 bash engine-q4e/build.sh` (upstream fixes sm_60); extra nvcc flags from `Q4E_NVFLAGS`.
2. **ggml-org's GGUF**: q4e was written for Unsloth's UD-Q4_K_XL. ggml-org's Q4_K_M differs: PLE table in Q5_0 and token_embd
   in Q4_K (row decoders added), K-quant and BF16 dense matrices where the window kernels want Q8_0 (converted to Q8_0 at load,
   one part at a time for the fused qkv/qkvz/beta-alpha matrices), Q4_K `ssm_out` in 128-column heads (adjacent column ranges
   merged), and the MTP layer in a separate file (`Q4E_EXTRA_GGUF`: only the tensors the model lacks are taken from it).
3. **Memory: 12 GB instead of 16.** After the weights only 84 MiB were left on each card.
   - The Q6_K down experts of 20 layers are requantized to **Q5_K** at load, like Unsloth's UD-Q4_K_XL (a port of llama.cpp's
     `quantize_row_q5_K_ref`, MIT): −480 MiB a card, a largest per-layer error of 1.8-3.9 % of max |w|, and the same coding
     score as llama.cpp with the original Q6_K file. `Q4E_KEEP_Q6K=1` keeps Q6_K.
   - `Q4E_SNAP_T`: GDN snapshots only for draft windows up to that many tokens (MTP 3 needs 5).
   - `Q4E_GRAPH_T`: exact CUDA graphs only up to that many tokens, the generic graph above.
   - `-DQ4E_QSA_SEG=16384`: the prompt reader's K/V staging buffers at 32 MiB instead of 128.
   - The two-level K/V cache threshold follows the real prompt chunk (`Q4E_PF_CHUNK`) instead of a fixed 4096.
4. **Prompt reading in f32.** On GP102 cards FP16 arithmetic runs at 1/64 of the f32 rate, so upstream's chunked reader
   (HFMA2, weights decoded to f16) read prompts at **40 tokens/s**, slower than the decode windows (220). `k_gemm32` is the same
   tiled product with weights decoded straight to f32 (the byte in the mantissa of 2^23), FFMA in f32, and shared memory laid
   out as two planes of float4 within the 48 KB sm_61 allows: **810-860 tokens/s**. `Q4E_PF32=0` goes back to the f16 product.
   llama.cpp and Strata still read long prompts faster on these cards; an int8 (dp4a) product is the next step.
   - Expert tiles of 16 slots (`Q4E_PF32_MOE=1`): with 512-token chunks each half chunk gives an expert about 8 tokens, and
     upstream's 32-slot tiles were three quarters empty: +3 % on reading, the same tokens.
   - First-token KL against reading the same prompts through the decode windows (6 prompts): 0.025 for f32, 0.030 for
     upstream's f16 reader.
   - `Q4E_PF_CFG` selects the dense tile shape (2, upstream's default, is still the fastest here).

## Build and run

```
CUDA=/usr/local/cuda-12.9 HOSTCXX=g++-13 ARCH=sm_61 Q4E_NVFLAGS="-DQ4E_QSA_SEG=16384" bash engine-q4e/build.sh
```

Settings used for the 64K server on 2 × 12 GB:

```
Q4E_EXTRA_GGUF=/path/to/mtp-Qwen4-35B-A3B-Q4_K_M.gguf   # the MTP layer
Q4E_FOLD=0              # the fold reads token_embd as IQ4_NL; ggml-org's is Q4_K
Q4E_PF=1 Q4E_PF_CHUNK=512 Q4E_PF_TSKIP=1 Q4E_PF32_MOE=1   # f32 reader, 512-token chunks (1,024 do not fit)
Q4E_KV_CACHE=6144       # K/V positions on the cards, the rest in host memory
Q4E_SNAP_T=5 Q4E_GRAPH_T=4
Q4E_KV_KEEP_MIB=300 Q4E_KV_KEEP_TIER_MIB=300
engine args: --native Qwen4-35B-A3B-Q4_K_M.gguf --mtp nextn --draft-vocab draft_vocab_latin.bin --max-context 65536 --spec 3
```

## Limits

- Tested only on two Titan Xp 12 GB. A GTX 1080 Ti (11 GB) will most likely not fit; a Quadro P5000/P6000 (sm_61, 16/24 GB)
  should, but is untested.
- Pictures are not supported in this port, and the MTP layer stays Q4_K (the Q8_0 one does not fit).
- Pascal is frozen at NVIDIA driver 580 and CUDA 12.9.

## Credits

q4e and Scream-P100 are by Megla123 (MIT). The Q5_K quantizer follows llama.cpp's (MIT). The port was written with an AI coding
agent (Claude) and measured on the machine above.
