# docs

Design notes for Fish Doctor. Keep this folder updated as the project grows.

## Check lifecycle of one fish

```mermaid
stateDiagram-v2
    [*] --> Tracking: fish appears
    Tracking --> Checking: id assigned
    Checking --> Checking: collect frames, left and right sides
    Checking --> Healthy: both sides seen, no issues
    Checking --> NeedsAttention: both sides seen, issues found
    Healthy --> Healthy: fish returns, tick kept
    NeedsAttention --> NeedsAttention: fish returns, verdict kept
```

## Deploy plan

1. Add a `Dockerfile` (Python 3.11, `pip install -r requirements.txt`, `streamlit run app.py`).
2. Host on a cloud service that supports containers.
3. Live camera in the browser needs a WebRTC component (planned).

## Images

Put screenshots and demo GIFs in `docs/images/` and link them here and in the main README.
