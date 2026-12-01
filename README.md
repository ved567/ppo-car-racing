# PPO Car Racing

I built a simulated race car that learns to steer, accelerate, and brake using
only what it sees on screen. After learning from a camera-only driver's examples
and fine-tuning in the simulator, it covered **59.2% of each test track on
average, up from 39.8%**.

<a name="improving-ppo-with-driving-demonstrations"></a>

## PPO benchmark results

The improved car drove farther on **8 of 10 unseen tracks**. Both versions
drove the same tracks with the same 1,000-step limit.

| Metric | Original PPO | After imitation and fine-tuning |
| --- | ---: | ---: |
| Average portion of track covered | 39.8% | **59.2% (+19.4 percentage points)** |
| Average simulator reward | 298.18 | **491.77** |
| Completed test laps | 0/10 | 0/10 |

![Paired track coverage for original and improved PPO on all 10 test tracks](ppo-track-coverage.png)

## See the car drive

[![PPO driving through a turn during the completed validation lap](ppo-imitation-demo.gif)](https://github.com/ved567/ppo-car-racing/releases/download/ppo-imitation/ppo-validation-lap.mp4)

[Watch the full validation lap](https://github.com/ved567/ppo-car-racing/releases/download/ppo-imitation/ppo-validation-lap.mp4) ·
[Watch the best held-out run](https://github.com/ved567/ppo-car-racing/releases/download/ppo-imitation/ppo-best-held-out-run.mp4) ·
[Download per-track results](https://github.com/ved567/ppo-car-racing/releases/download/ppo-imitation/ppo-imitation-results.json)

## How it works

The learned driver uses four consecutive camera frames to decide how to steer,
accelerate, or brake. The camera-only teacher scores 39 paths from RGB pixels.
I collected 5,728 driving examples across 12 tracks and used them to teach the PPO policy
the driver's steering and pedal actions, and then fine-tuned with 4,096
simulator steps. I selected the checkpoint on four separate validation tracks,
then tested both checkpoints on the same 10 held-out seeds (53000–53009)
under Gymnasium's standard 1,000-step limit.

The new policy completed a validation lap in 868 steps. Its best held-out
run covered 92.6% of the track.

After [installing](#install) and [training the original checkpoint](#train),
reproduce the experiment:

```sh
python experiments/imitation_warm_start.py runs/seed-42/best_model.zip runs/ppo-imitation
```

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
