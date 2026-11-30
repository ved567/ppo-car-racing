import numpy as np

FRAME_SIZE = 96
CAR_X = 47.5
CAR_Y = 72
HORIZONTAL_SCALE = 0.8


def _candidate_paths():
    curvatures = np.linspace(-0.095, 0.095, 39)
    distances = np.arange(7, 43, 2)[None, :, None]
    lateral_samples = np.array([-7, -4, 0, 4, 7])[None, None, :]
    heading = curvatures[:, None, None] * distances

    # Sample constant-curvature arcs and nearby pixels across the road.
    # The sinc form is also valid for the straight path at zero curvature.
    forward = distances * np.sinc(heading / np.pi)
    sideways = distances * 0.5 * heading * np.sinc(heading / (2 * np.pi)) ** 2
    x = CAR_X + HORIZONTAL_SCALE * (sideways + lateral_samples * np.cos(heading))
    y = CAR_Y - forward + lateral_samples * np.sin(heading)
    columns = np.rint(x).astype(int)
    rows = np.rint(y).astype(int)
    in_view = (
        (columns >= 0) & (columns < FRAME_SIZE)
        & (rows >= 0) & (rows <= 80) & (np.abs(heading) < 1.9)
    )
    weights = np.linspace(1.6, 0.5, distances.size)
    return curvatures, rows.clip(0, FRAME_SIZE - 1), columns.clip(0, FRAME_SIZE - 1), in_view, weights


CURVATURES, ROWS, COLUMNS, IN_VIEW, DISTANCE_WEIGHTS = _candidate_paths()


class VisionDriver:
    """Follow the gray road in Gymnasium's default 96 × 96 RGB camera."""

    def __init__(self):
        self.frames = 0
        self.steering = 0.0

    def action(self, pixels):
        self.frames += 1
        if self.frames < 35:
            # The camera zooms in at the start of each episode.
            return np.array([0, 0.33], dtype=np.float32)

        red = pixels[..., 0]
        road = (red >= 65) & (red <= 160) & (np.ptp(pixels, axis=-1) <= 5)
        road_hits = (road[ROWS, COLUMNS] & IN_VIEW).mean(axis=2)
        scores = road_hits @ DISTANCE_WEIGHTS - 0.35 * np.abs(CURVATURES) / 0.095
        curvature = CURVATURES[scores.argmax()]

        target_steering = np.clip(curvature * 17, -1, 1)
        self.steering = 0.22 * self.steering + 0.78 * target_steering

        # Use the rendered speed indicator to decide when to brake for curves.
        speed_indicator = int(pixels[92, 13, 0])
        turn = abs(curvature) / 0.055
        if speed_indicator >= 165 and turn > 0.4:
            pedal = -0.91
        elif speed_indicator >= 160 or (speed_indicator >= 60 and turn > 0.68):
            pedal = -0.35
        else:
            pedal = 0.22 if speed_indicator >= 60 else 0.52
        return np.array([self.steering, pedal], dtype=np.float32)
