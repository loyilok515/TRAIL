# Runtime of the live 3D pipeline: 0011SET (Orin, aarch64)

242 captures, median interval 1.877 s (wall). Times in ms unless marked.

## Findings

- Backlog clears in every transition between passes (transitions where the queue was empty at least once: frontend queue 12/12, mapper inbox 12/12, captures waiting 12/12).
- No growth of the backlog at pass ends from pass to pass (slopes: front-end queue 0.0, mapper queue 0.0 per pass).
- After the last capture: front-end queue empty after 0.43 s, mapper caught up after 0.57 s, final map 42.2 s.
- Loop-closure checks grow with the flight (time ~ captures^0.51); projected 2.4 s at 500 captures, 3.5 s at 1000 captures, 4.9 s at 2000 captures.

Image scale 0.6941; CPU worker threads: yes; keyframes 119 of 242 (49%); cross-line pairs 374 (3.14 per keyframe), consecutive 474; features: peak 102 captures in RAM, 23 keyframes on disk, 4 read back (55.1 ms), spilled in 479.7 ms

## Utilisation (share of the time each process was working)

| Process | Whole flight | On passes | In transitions | Busiest 10.0 s |
|---|---|---|---|---|
| Front-end main thread (GPU) | 41% | 47% | 22% | 93% |
| Front-end prep thread (CPU) | 4% | 4% | 3% | 12% |
| Front-end post thread (CPU) | 6% | 8% | 0% | 16% |
| Mapper process (CPU) | 14% | 15% | 14% | 29% |

Mapper CPU time per wall time while working: 1.37 (BLAS / OpenCV threads).

## Backlog per pass and per transition

Captures waiting / front-end matching queue / mapper queue: at the segment's end (max in it). Latency: capture released -> its trees in the map, median / max (s).

| # | Segment | Lines | Captures | Start s | Length s | Front-end busy | Mapper busy | Captures waiting | Matching queue | Mapper queue | Latency s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | transition | 0 | 4 | 0.0 | 6.5 | 16% | 3% | 0 (0; min 0) | 0 (1; min 0) | 0 (0; min 0) | 0.44 / 0.53 |
| 1 | pass | 0 | 19 | 6.5 | 39.2 | 33% | 8% | 0 (0; min 0) | 0 (2; min 0) | 0 (0; min 0) | 0.92 / 1.04 |
| 2 | transition | 0,1 | 2 | 45.7 | 2.3 | 42% | 17% | 0 (0; min 0) | 0 (3; min 0) | 0 (0; min 0) | 0.64 / 0.65 |
| 3 | pass | 1 | 16 | 48.0 | 20.9 | 54% | 15% | 0 (1; min 0) | 0 (4; min 0) | 0 (1; min 0) | 0.92 / 0.98 |
| 4 | transition | 1 | 1 | 68.9 | 4.9 | 8% | 3% | 0 (0; min 0) | 0 (1; min 0) | 0 (0; min 0) | 0.63 / 0.63 |
| 5 | pass | 2 | 18 | 73.9 | 15.1 | 92% | 32% | 0 (1; min 0) | 0 (22; min 0) | 0 (2; min 0) | 1.03 / 2.04 |
| 6 | transition | 2,3 | 4 | 88.9 | 9.7 | 19% | 10% | 0 (0; min 0) | 0 (3; min 0) | 3 (3; min 0) | 0.61 / 1.09 |
| 7 | pass | 3 | 15 | 98.7 | 15.4 | 70% | 23% | 0 (1; min 0) | 0 (7; min 0) | 0 (4; min 0) | 0.92 / 1.32 |
| 8 | transition | 3,4 | 3 | 114.1 | 5.8 | 24% | 20% | 0 (0; min 0) | 0 (4; min 0) | 5 (5; min 0) | 0.64 / 1.04 |
| 9 | pass | 4 | 17 | 119.9 | 24.2 | 51% | 16% | 0 (1; min 0) | 0 (11; min 0) | 0 (3; min 0) | 1.0 / 1.45 |
| 10 | transition | 4 | 2 | 144.0 | 2.2 | 36% | 16% | 0 (1; min 0) | 0 (1; min 0) | 0 (1; min 0) | 0.62 / 0.63 |
| 11 | pass | 5 | 15 | 146.2 | 20.6 | 53% | 21% | 0 (1; min 0) | 0 (16; min 0) | 0 (4; min 0) | 1.25 / 1.51 |
| 12 | transition | 5,6 | 8 | 166.9 | 28.9 | 14% | 6% | 0 (0; min 0) | 0 (5; min 0) | 0 (0; min 0) | 0.55 / 0.6 |
| 13 | pass | 6 | 16 | 195.8 | 33.1 | 41% | 11% | 0 (0; min 0) | 0 (5; min 0) | 0 (1; min 0) | 0.99 / 1.05 |
| 14 | transition | 6,7 | 2 | 228.9 | 4.3 | 35% | 51% | 0 (0; min 0) | 0 (4; min 0) | 0 (5; min 0) | 1.31 / 1.96 |
| 15 | pass | 7 | 17 | 233.1 | 33.2 | 44% | 12% | 0 (1; min 0) | 0 (5; min 0) | 0 (2; min 0) | 0.97 / 1.01 |
| 16 | transition | 7,8 | 2 | 266.4 | 3.5 | 30% | 46% | 0 (0; min 0) | 0 (4; min 0) | 5 (5; min 0) | 1.29 / 1.98 |
| 17 | pass | 8 | 18 | 269.8 | 35.9 | 43% | 12% | 0 (0; min 0) | 0 (5; min 0) | 0 (5; min 0) | 0.96 / 1.01 |
| 18 | transition | 8 | 2 | 305.8 | 4.0 | 26% | 11% | 0 (0; min 0) | 0 (5; min 0) | 0 (0; min 0) | 0.61 / 0.62 |
| 19 | pass | 9 | 17 | 309.8 | 33.6 | 44% | 17% | 0 (0; min 0) | 0 (5; min 0) | 0 (5; min 0) | 1.0 / 1.81 |
| 20 | transition | 9 | 2 | 343.4 | 3.7 | 29% | 12% | 0 (0; min 0) | 0 (5; min 0) | 0 (0; min 0) | 0.61 / 0.61 |
| 21 | pass | 10 | 17 | 347.1 | 34.1 | 45% | 16% | 0 (0; min 0) | 0 (5; min 0) | 0 (5; min 0) | 0.98 / 1.86 |
| 22 | transition | 10,11 | 3 | 381.3 | 6.0 | 30% | 37% | 0 (0; min 0) | 0 (5; min 0) | 0 (5; min 0) | 0.58 / 1.87 |
| 23 | pass | 11 | 14 | 387.3 | 32.9 | 38% | 10% | 0 (0; min 0) | 0 (5; min 0) | 0 (1; min 0) | 0.98 / 1.02 |
| 24 | transition | 11 | 8 | 420.1 | 17.0 | 26% | 9% | 0 (0; min 0) | 0 (6; min 0) | 0 (1; min 0) | 0.56 / 0.76 |

## Latency: capture released -> its trees in the map (ms, median / p90 / max)

- all captures: 960.7 / 1247.1 / 2037.3
- on passes: 969.2 / 1280.7 / 2037.3
- in transitions: 599.3 / 980.8 / 1984.3

## End of the flight

- last capture released at 435.2 s; 2 pairs still queued in the front-end, done 0.43 s later
- mapper handled its last message 0.57 s after the last release
- final map (last closures, de-duplication, full adjustment, outputs): 42.2 s

## Front-end per capture (median / p90 / max)

| Stage | Passes | Transitions |
|---|---|---|
| read (camera thread) | 15.3 / 20.7 / 51.8 | 15.8 / 22.1 / 26.6 |
| preprocessing (parse, reflectance, align, composite) | 67.1 / 96.8 / 147.4 | 65.5 / 84.4 / 100.3 |
| XFeat features | 91.7 / 100.6 / 111.8 | 97.1 / 104.2 / 108.5 |
| crown detection (network) | 382.7 / 397.2 / 416.6 | – |
| overlap removal + NDVI / PRI | 111.6 / 126.2 / 163.8 | – |
| saving frame / masks | 28.4 / 35.0 / 49.3 | 11.9 / 13.3 / 16.5 |
| cross-line candidate search | 1.19 / 9.52 / 12.4 | 1.18 / 6.9 / 8.26 |
| own work, all stages | 677.9 / 712.1 / 741.0 | 176.5 / 193.0 / 206.3 |
| main-thread step (wall) | 481.3 / 504.0 / 530.1 | 102.1 / 118.6 / 139.2 |

## Front-end per pair (median / p90 / max; n)

| Step | ms | n |
|---|---|---|
| consecutive: feature extraction of the turned capture | 0.0 / 0.0 / 146.7 | 474 |
| consecutive: matching (GPU) | 101.8 / 117.4 / 159.0 | 474 |
| consecutive: whole step (wall) | 102.9 / 119.7 / 254.0 | 474 |
| cross-line: feature extraction of the turned capture | 0.0 / 0.0 / 108.8 | 374 |
| cross-line: matching (GPU) | 83.5 / 96.2 / 136.9 | 374 |
| cross-line: whole step (wall) | 85.2 / 99.4 / 204.1 | 374 |
| matches per pair | 4346.0 / 7235.0 / 12539.0 | 848 |
| recording messages / matches to disk | 0.0 / 1.54 / 11.07 | 1090 |

## Mapper (median / p90 / max; n; total s)

| Step | ms | n | total s |
|---|---|---|---|
| capture message (wall) | 180.1 / 216.8 / 312.8 | 242 | 42.85 |
|   3D pair checks (consecutive partners) | 46.5 / 70.1 / 100.5 | 242 | 11.83 |
|   window bundle adjustment | 94.5 / 113.0 / 159.1 | 242 | 22.21 |
|   crown links | 23.2 / 35.3 / 145.6 | 242 | 5.6 |
|   association + tree points | 12.4 / 16.2 / 21.1 | 242 | 2.57 |
|   loop-closure checks inside it | – | – | – |
| cross-line pair message (3D check; wall) | 22.3 / 30.5 / 54.7 | 374 | 8.42 |
| line-end message (loop closures; wall) | 1071.0 / 1633.2 / 1647.1 | 11 | 11.46 |
| loop-closure check with pending pairs | 1485.2 / 1624.6 / 1646.7 | 13 | 14.89 |
|   full bundle adjustments in it | 166.3 / 286.1 / 312.8 | 11 | 1.94 |
| full bundle adjustment (each) | 97.9 / 207.8 / 312.8 | 36 | 4.35 |
| canopy surface rebuild | 3.1 / 4.8 / 5.2 | 84 | 0.25 |
| tree points update | 0.9 / 59.8 / 239.2 | 1208 | 20.58 |

## Growth with the flight (what limits a larger field)

- mapper per capture, closures excluded: median 163.7 ms in the first third of the flight, 186.8 ms in the last; slope 13.96 ms per 100 captures
- by stage, median in the first / last third (ms): 3D pair checks 45.1 / 47.3, window bundle adjustment 92.2 / 101.1, crown links 19.7 / 25.5, association 12.2 / 12.7
- front-end cross-line candidate search: slope 1.943 ms per 100 captures (last capture 1.17 ms)
- loop-closure checks with a full adjustment: 11; time ~ captures^0.51; projected 2433 ms at 500, 3456 ms at 1000, 4908 ms at 2000
- fe_rss_mb: peak 1749 MB, 136.4 MB per 100 captures
- mapper_rss_mb: peak 128 MB, 10.6 MB per 100 captures
- ram_used_mb: peak 5425 MB, 7.2 MB per 100 captures

## tegrastats

- power_busy_W 9.31, power_peak_W 13.418, gpu_busy_share 0.295, gpu_mean_pct 27.8, temp_peak_C 53.656, ram_peak_MB 5287, samples 1049

## Memory (MB)

- torch_allocated_peak_MB 753, torch_reserved_peak_MB 1212, frontend_rss_peak_MB 1750, system_ram_total_MB 7620, system_ram_used_start_MB 3962, system_ram_used_peak_MB 5425, swap_used_peak_MB 554, mapper_rss_peak_MB 127.87890625
