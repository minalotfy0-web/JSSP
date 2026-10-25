import os


def get_latest_run(base: str = "runs") -> str:
    """Return the path of the most recent runs/<date>/<time> directory."""

    if not os.path.isdir(base) or not os.listdir(base):
        raise FileNotFoundError(f"No training runs found in '{base}/'. Run train.py first.")

    latest_date = sorted(os.listdir(base))[-1]
    latest_time = sorted(os.listdir(os.path.join(base, latest_date)))[-1]

    return os.path.join(base, latest_date, latest_time)
