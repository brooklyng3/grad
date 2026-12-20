# Runtime and Query-Overhead Benchmark

Reproducible runtime benchmark for the thesis attack suite: single-pass WGAN,
WGAN best-of-10, FGSM, PGD-50, bounded DeepFool, the clean defender baseline,
and the 10-epoch WGAN training cost.

The script writes only under `analysis/runtime_overhead/outputs/` and modifies
no checkpoints, splits, or source files outside this folder.

## Reproduce

From the repository root:

```bash
.venv/bin/python analysis/runtime_overhead/runtime_overhead.py
```

Optional flags:

```bash
--samples 1024
--stream_samples 200
--batch_size 256
--repeats 5
--wgan_eps 16.0
--wgan_retries 10
--fgsm_eps 2.0
--pgd_eps 2.0
--pgd_steps 50
--deepfool_steps 50
--deepfool_step 0.1
--deepfool_max_eps 2.0
--seed 42
--device cuda
```

The default run took roughly 2.3 hours on this host. Most of that time is the
streaming wall-clock and CUDA-event passes for 50-step PGD and DeepFool over
1,000 batch-size-1 packets: each packet takes about 1.65 s (PGD) or 1.95 s
(DeepFool) in streaming mode. Use smaller `--stream_samples` or `--repeats` for
a quicker smoke run.

## Protocol

- **Fixed sample:** 1,024 packets drawn uniformly with seed 42 from the 5,462
  baseline-detected scanning eval packets. The scanning eval cohort contains
  6,667 packets in total.
- **Streaming subset:** the first 200 packets of that fixed sample, repeated 5
  times, for 1,000 per-packet timings.
- **Batched mode:** 256-packet batches over the full fixed sample, 5 repeats.
  1,024 / 256 = 4 full batches, no partial tail.
- **Attacks:** FGSM at eps = 2.0; PGD-50 at eps = 2.0 with step 0.2; bounded
  DeepFool at at most 50 iterations, step 0.1, max eps = 2.0; WGAN additive
  checkpoints at eps = 16.0.
- **Warmups, disk I/O, and host-to-device copies** are excluded. The input
  tensor is preloaded on the GPU and reused.
- **Streaming wall clock** is the primary per-packet metric. It includes Python
  and autograd dispatch overhead.
- **CUDA-event time** is a separate device-stream submetric from first to last
  kernel. For multi-step attacks it can include idle gaps between kernel
  launches and is not pure kernel compute time.
- Latency distributions report p50 as the median. Cumulative totals,
  wall-clock break-even, scaling projections, and query break-even use
  per-packet means.

## Query accounting

Per packet from the streaming batch-size-1 pass:

| Method | Defender F | Defender B | Generator G | Iter/draw p50 | Iter/draw mean |
|---|---:|---:|---:|---:|---:|
| Clean baseline | 1 | 0 | 0 | 0 | 0 |
| FGSM | 2 | 1 | 0 | 0 | 0 |
| PGD-50 | 51 | 50 | 0 | 50 | 50 |
| DeepFool bounded | 51 | 50 | 0 | 50 | 50 |
| WGAN 1-draw | 1 | 0 | 1 | 1 | 1 |
| WGAN best-of-10 | 10 p50 / 7.67 mean | 0 | 10 p50 / 7.67 mean | 10 p50 | 7.67 mean |

The WGAN 1-draw scored row includes one final defender forward to score the
mutated packet. The separate generator-only submetric uses F = 0, B = 0, G = 1
and is reported in `query_overhead.csv`.

DeepFool used the full 50 iterations on every streaming packet in this sample;
no early stop occurred. WGAN best-of-10 stopped before the cap for some packets
(min 1 draw, max 10, mean 7.67). In batched mode, DeepFool and WGAN best-of-10
stop the whole batch when every packet in it has evaded. Query counts and query
break-even therefore use the streaming batch-size-1 pass.

## Batched latency

| Method | p50 ms/pkt | Mean ms/pkt | p50 pkts/s | Mean pkts/s |
|---|---:|---:|---:|---:|
| Clean baseline | 0.0331 | 0.0368 | 30,221.5 | 27,189.9 |
| FGSM | 0.1671 | 0.1769 | 5,985.5 | 5,653.4 |
| PGD-50 | 6.4406 | 6.5721 | 155.3 | 152.2 |
| DeepFool bounded | 8.8038 | 8.7194 | 113.6 | 114.7 |
| WGAN 1-draw | 0.0548 | 0.0557 | 18,245.8 | 17,968.7 |
| WGAN best-of-10 | 0.5224 | 0.5485 | 1,914.3 | 1,823.3 |

Batched mode amortizes GPU launch overhead. WGAN 1-draw is about 118x faster
per packet than PGD-50 and about 157x faster than bounded DeepFool.

## Streaming latency

| Method | Wall p50 (ms) | Wall p95 (ms) | Wall p99 (ms) | Wall mean +/- sd (ms) | CUDA event p50 (ms) |
|---|---:|---:|---:|---:|---:|
| Clean baseline | 8.641 | 19.343 | 27.820 | 10.227 +/- 3.900 | 8.821 |
| FGSM | 39.884 | 57.410 | 70.674 | 42.539 +/- 7.197 | 38.355 |
| PGD-50 | 1,652.0 | 2,296.8 | 2,477.9 | 1,743.4 +/- 302.0 | 1,767.5 |
| DeepFool bounded | 1,948.3 | 2,380.8 | 2,521.0 | 1,946.8 +/- 255.6 | 1,675.9 |
| WGAN 1-draw | 12.774 | 25.806 | 32.728 | 13.623 +/- 4.716 | 11.595 |
| WGAN best-of-10 | 143.972 | 188.278 | 207.004 | 118.005 +/- 63.885 | 135.253 |

The clean baseline's 8.6 ms per packet is mostly one-call GPU launch/queue
overhead in WSL2, not model compute. The same overhead is multiplied by 50
autograd steps in streaming PGD and DeepFool. WGAN best-of-10 has p50 latency
above its mean because the median packet uses all 10 draws while a minority
evades after 1-9 draws.

## Wall-clock break-even

WGAN total = training + inference. The primary estimate uses the median 97.51 s
training cost and mean batched inference. At eps = 16 the recorded training cost
is 84.93 s; the full recorded range is 80.56-102.80 s.

| WGAN | Alternative | Gap mean ms/pkt | N* wall primary | At eps = 16 | Range |
|---|---|---:|---:|---:|---:|
| WGAN 1-draw | PGD-50 | 6.5165 | 14,964 | 13,034 | 12,363-15,776 |
| WGAN 1-draw | DeepFool bounded | 8.6638 | 11,255 | 9,803 | 9,299-11,866 |
| WGAN 1-draw | FGSM | 0.1212 | 804,335 | 700,566 | 664,519-847,970 |
| WGAN best-of-10 | PGD-50 | 6.0237 | 16,188 | 14,100 | 13,374-17,067 |
| WGAN best-of-10 | DeepFool bounded | 8.1710 | 11,934 | 10,395 | 9,860-12,582 |
| WGAN best-of-10 | FGSM | -0.3716 | n/a | n/a | n/a |

After roughly 11,000-16,000 packets, WGAN plus training is faster than
batched PGD-50 or bounded DeepFool. WGAN 1-draw does not beat FGSM until about
804,000 packets, beyond the full 642,516 attack population; at the full
population, WGAN 1-draw totals 133.3 s versus 113.7 s for FGSM. WGAN best-of-10
is slower per packet than FGSM and has no finite wall-clock crossover.

Streaming-mode crossovers are much smaller because per-packet PGD/DeepFool
launch overhead dominates: 57 packets versus PGD-50, 51 versus DeepFool, and
3,373 versus FGSM for WGAN 1-draw. Both timing modes are in `breakeven.csv`.

## Query break-even

Hardware-independent N* for the timed training segment and the full
`train_loop` call. Counts scale with mean queries per packet.

| WGAN | Alternative | N* fwd timed | N* fwd full | N* bwd timed | N* bwd full |
|---|---|---:|---:|---:|---:|
| WGAN 1-draw | PGD-50 | 2,197 | 2,757 | 1,997 | 1,997 |
| WGAN 1-draw | DeepFool bounded | 2,197 | 2,757 | 1,997 | 1,997 |
| WGAN best-of-10 | PGD-50 | 2,535 | 3,182 | 1,997 | 1,997 |
| WGAN best-of-10 | DeepFool bounded | 2,535 | 3,182 | 1,997 | 1,997 |

Against FGSM, WGAN 1-draw's forward crossover is 109,840 timed / 137,840 full;
WGAN best-of-10 has no forward crossover because it uses more defender forwards
per packet than FGSM.

## Scaling projections

Batched mean inference, primary 97.51 s training for WGAN rows:

| Method | 214,172 packets | 642,516 packets |
|---|---:|---:|
| Clean baseline | 7.9 s | 23.6 s |
| FGSM | 37.9 s | 113.7 s |
| PGD-50 | 1,407.6 s | 4,222.7 s |
| DeepFool bounded | 1,867.5 s | 5,602.4 s |
| WGAN 1-draw | 109.4 s | 133.3 s |
| WGAN best-of-10 | 215.0 s | 449.9 s |

## Training provenance

The WGAN timer includes the 10 epoch loops and the per-epoch 1,000-packet
selection holdout. It excludes initial data loading, the final test, and
checkpoint writes. The five recorded 10-epoch wall times are 80.56, 84.93,
97.51, 101.81, and 102.80 s; 97.51 s is the median and the primary conservative
point estimate. The eps = 16 run was 84.93 s. The JSON summaries do not store
wall time, so the seconds come from the run logs on the same host.

Each epoch runs 78 batches of 128, covering 9,984 of 10,000 samples. The final
16 samples are dropped by the integer batch count, equivalent to
`drop_last=True`; this is a manual slice loop, not a PyTorch `DataLoader`.

Defender query counts:

| Scope | Defender forwards | Defender backwards |
|---|---:|---:|
| Timed training segment | 109,840 | 99,840 |
| Full `train_loop` call | 137,840 | 99,840 |

The timed segment is 10 epochs x 9,984 batch forwards/backwards plus 10 x 1,000
selection forwards. The full call adds 20,000 training-pool detection forwards,
6,000 holdout-load forwards, and 2,000 final-test forwards (original and
adversarial test batches).

## Environment

- CPU: Intel Core i5-9400F, 6 logical CPUs in WSL2.
- GPU: NVIDIA GeForce GTX 1660 SUPER, 6,144 MiB.
- Python 3.12.3, PyTorch 2.5.1+cu121, CUDA 12.1, cuDNN 90100.
- WSL2 kernel 6.6.87.2-microsoft-standard-WSL2.
- Peak benchmark VRAM: 19.7 MiB allocated / 24.0 MiB reserved.

## Outputs

| File | Contents |
|---|---|
| `outputs/latency_batched.csv` | 5-repeat batched total/mean time, ms/pkt, packets/s, IQR |
| `outputs/latency_streaming.csv` | 1,000 per-packet wall and CUDA-event elapsed percentiles |
| `outputs/query_overhead.csv` | Per-packet defender/generator counts and empirical spreads |
| `outputs/breakeven.csv` | Wall-clock and query crossovers with training scenarios |
| `outputs/scaling.csv` | Projected total runtime at four attack populations |
| `outputs/training_provenance.csv` | Epoch/holdout/query details and recorded wall times |
| `outputs/environment.csv` | Host, GPU, Python, PyTorch, and CUDA versions |
| `outputs/summary.md` | Generated report with full tables |
| `outputs/figures/runtime_break_even.png` | Streaming p50 latency bars and batched-mean cumulative crossover |
| `outputs/figures/runtime_break_even.svg` | Vector version |

## Caveats

- The comparison is operational, not budget-matched: FGSM/PGD/DeepFool use
  eps = 2.0 while WGAN uses eps = 16.0.
- Streaming absolute milliseconds are sensitive to WSL2 launch and synchronization
  overhead. Ratios, batched throughput, and hardware-independent query N* are
  the more portable results.
- The fixed sample covers baseline-detected scanning eval packets only. Flood
  and full-population extrapolation are projections, not re-measurements.
- Wall-clock break-even uses the median recorded WGAN training time; the eps =
  16 and observed range values are reported alongside it.
- No LaTeX is emitted.
