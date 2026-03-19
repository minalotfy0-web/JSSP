import os

def get_latest_run():
    base = "runs"
    dates = sorted(os.listdir(base))
    latest_date = dates[-1]

    times = sorted(os.listdir(os.path.join(base, latest_date)))
    latest_time = times[-1]

    return os.path.join(base, latest_date, latest_time)
