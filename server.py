import os
import csv
import time
import uuid
import threading
from collections import deque

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from torchvision.models import resnet18, ResNet18_Weights

MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "1"))
MAX_WAIT_MS = float(os.getenv("MAX_WAIT_MS", "5"))
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")

app = FastAPI()
queue = deque()
queue_lock = threading.Lock()

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
# Load pretrained model once at startup
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to(device).eval()

# ImageNet normalization / preprocessing metadata
preprocess = weights.transforms()

with torch.no_grad():
    dummy = torch.randn(1, 3, 224, 224, device=device)
    _ = model(dummy)

class PredictRequest(BaseModel):
    value: float = 1.0

class PendingRequest:
    def __init__(self, payload):
        self.id = str(uuid.uuid4())
        self.payload = payload
        self.arrival_time = time.time()
        self.dispatch_time = None
        self.finish_time = None
        self.result = None
        self.event = threading.Event()

def make_batch_tensor(batch_payloads: list[dict]) -> torch.Tensor:
    """
    For fast testing, create synthetic image tensors.
    Each request becomes one 3x224x224 image.
    The `value` field lightly perturbs the tensor so requests are not identical.
    """
    batch_tensors = []

    for payload in batch_payloads:
        value = float(payload.get("value", 1.0))

        # Create a synthetic RGB image tensor in [0, 1]
        img = torch.rand(3, 224, 224)
        img = torch.clamp(img * value, 0.0, 1.0)

        # Apply pretrained model transforms
        img = preprocess(img)
        batch_tensors.append(img)

    return torch.stack(batch_tensors).to(device)

def model_infer(batch_payloads: list[dict]) -> list[dict]:
    inputs = make_batch_tensor(batch_payloads)

    with torch.no_grad():
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_idxs = torch.max(probs, dim=1)

    results = []
    for i in range(len(batch_payloads)):
        results.append({
            "predicted_class": int(top_idxs[i].item()),
            "confidence": float(top_probs[i].item()),
        })
    return results

def log_requests(batch: list[PendingRequest]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "request_log.csv")
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow([
                "request_id",
                "arrival_time",
                "dispatch_time",
                "finish_time",
                "latency_ms",
                "batch_size",
                "queue_wait_ms"
            ])

        for req in batch:
            latency_ms = (req.finish_time - req.arrival_time) * 1000.0
            queue_wait_ms = (req.dispatch_time - req.arrival_time) * 1000.0

            writer.writerow([
                req.id,
                req.arrival_time,
                req.dispatch_time,
                req.finish_time,
                latency_ms,
                len(batch),
                queue_wait_ms
            ])

def batching_worker() -> None:
    while True:
        batch = []

        with queue_lock:
            if queue:
                oldest_wait_ms = (time.time() - queue[0].arrival_time) * 1000.0
                if len(queue) >= MAX_BATCH_SIZE or oldest_wait_ms >= MAX_WAIT_MS:
                    for _ in range(min(MAX_BATCH_SIZE, len(queue))):
                        batch.append(queue.popleft())

        if not batch:
            time.sleep(0.001)
            continue

        dispatch_time = time.time()
        for req in batch:
            req.dispatch_time = dispatch_time

        outputs = model_infer([req.payload for req in batch])

        finish_time = time.time()
        for req, out in zip(batch, outputs):
            req.result = out
            req.finish_time = finish_time
            req.event.set()

        log_requests(batch)

@app.on_event("startup")
def startup_event() -> None:
    print(f"Using device: {device}")
    thread = threading.Thread(target=batching_worker, daemon=True)
    thread.start()

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": str(device),
        "max_batch_size": MAX_BATCH_SIZE,
        "max_wait_ms": MAX_WAIT_MS,
    }

@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    pending = PendingRequest(req.model_dump())

    with queue_lock:
        queue.append(pending)

    pending.event.wait()
    return pending.result