# PPO Car Racing

Train a reinforcement learning agent to drive from pixels in Gymnasium
`CarRacing-v3`. A convolutional PPO policy sees four consecutive 84 × 84
grayscale frames. It outputs steering and a signed pedal signal that maps to
throttle or braking.

## Camera-only driving benchmark

The camera-only driver identifies the gray road in the RGB frame, scores
39 candidate paths by road coverage, and brakes for sharp turns. Both drivers
use pixels for decisions. Gymnasium's track counters are used only to score
lap completion and coverage.

Both drivers ran on the same 10 held-out tracks (seeds 44000–44009) under each
step limit. The 1,500-step run is a separate comparison with a longer time
budget for both drivers.

| Step limit | Camera-only laps | PPO laps | Camera-only coverage | PPO coverage |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0/10 | 0/10 | 82.4% | 35.5% |
| 1,500 | 2/10 | 0/10 | 87.0% | 35.5% |

- [Watch a completed lap (MP4)](https://github.com/ved567/ppo-car-racing/releases/download/vision-benchmark/vision-completed-lap.mp4)
- [Download the per-track results and replays](https://github.com/ved567/ppo-car-racing/releases/tag/vision-benchmark)

Reproduce the comparison after training a PPO checkpoint:

```sh
ppo-racing compare-vision runs/seed-42/best_model.zip --seed 44000 --episodes 10
ppo-racing compare-vision runs/seed-42/best_model.zip --seed 44000 --episodes 10 \
  --max-episode-steps 1500 --output runs/vision-benchmark.json --record runs/vision-replay
```

## Results and replays

The main run trained for **1,001,472 simulator steps**. The best validation
checkpoint, saved at step 225,000, scored **343.63** mean reward versus **−41.49**
for a random driver on the same 10 benchmark tracks. It finished **0 of 10 laps**
and reached **94.3% track coverage** on its best attempt.

| Follow-up experiment | Tracks | Original | Experiment |
| --- | ---: | ---: | ---: |
| Continued PPO training (mean reward) | 10 | 343.63 | 254.85 |
| Off-track penalty (mean coverage) | 5 fresh | 33.7% | 33.3% |
| 25% less throttle at evaluation (mean coverage) | 10 fresh | 27.7% | 31.3% |

- [Watch the 94.3% run (MP4)](https://github.com/ved567/ppo-car-racing/releases/download/v0.1.0/ppo-seed-20007.mp4)
- [Watch the reduced-throttle example (MP4)](https://github.com/ved567/ppo-car-racing/releases/download/v0.1.0/reduced-throttle-seed-42000.mp4)
- [Download all 12 replays and four per-track reports](https://github.com/ved567/ppo-car-racing/releases/tag/v0.1.0)
- [Main benchmark data (JSON)](https://github.com/ved567/ppo-car-racing/releases/download/v0.1.0/main-benchmark.json)

## Install

Use Python 3.11–3.13. These commands use macOS or Linux shell syntax.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video]'
```

## Train

```sh
ppo-racing train --output runs/seed-42 --seed 42 --steps 1000000
```

The run directory contains `final_model.zip`, training settings in
`training.json`, and periodic validation scores in `evaluations.npz`.
`best_model.zip` saves the policy with the highest mean validation reward.
Choose a fresh output directory for each run. PPO trains in full rollouts, so
the actual step count can be slightly higher than requested.

For a quick end-to-end smoke test on a fresh install:

```sh
ppo-racing train --output runs/smoke --steps 64 --envs 1 \
  --n-steps 64 --epochs 1 --eval-every 64 --eval-episodes 1
ppo-racing evaluate runs/smoke/final_model.zip --episodes 1
```

## Evaluate and record

```sh
ppo-racing evaluate runs/seed-42/best_model.zip --seed 20000 --episodes 10 \
  --output runs/seed-42/report.json

ppo-racing evaluate runs/seed-42/best_model.zip --seed 20000 --episodes 1 \
  --record runs/seed-42/replay
```

Evaluation gives PPO and a random driver the same track seeds and reports mean,
standard deviation, and per-track rewards. The default training, validation,
and final evaluation seeds use distinct ranges. Use `--watch` to open a live
simulator window. Set `SDL_VIDEODRIVER=dummy` for headless runs.

## References

- [Gymnasium CarRacing environment](https://gymnasium.farama.org/environments/box2d/car_racing/)
- [Stable Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
