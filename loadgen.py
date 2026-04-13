import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import requests

def send_one(url, session):
    try:
        session.post(url, json={"value": 1.0}, timeout=30)
    except Exception as e:
        print("request failed:", e)

def run_steady(url, rate, duration, workers=64):
    interval = 1.0 / rate
    end_time = time.time() + duration
    sent = 0

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            next_send = time.time()
            while time.time() < end_time:
                now = time.time()
                if now >= next_send:
                    executor.submit(send_one, url, session)
                    sent += 1
                    next_send += interval
                else:
                    time.sleep(min(0.001, next_send - now))

    print(f"scheduled {sent} requests")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--rate", type=int, default=20)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()

    run_steady(args.url, rate=args.rate, duration=args.duration, workers=args.workers)