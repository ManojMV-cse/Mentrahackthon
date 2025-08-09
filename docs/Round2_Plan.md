# Round 2 – Advanced Visual Understanding: Performance & Scale Plan

This document is a hands‑on blueprint to evolve a working Round 1 system (video event recognition + summary + multi‑turn chat) to a high‑throughput, low‑latency platform. All components are open‑source/self‑hosted to respect a free‑credits‑only model.


Phase 0 – Assumptions and Targets
- Input: up to 120 min video at 90 fps (≈648k frames).
- Hardware Profiles (pick one per environment):
  - P1: Single 24 GB GPU (e.g., L4/3090/4090). Baseline target: p95 < 1s/query, 1–4 concurrent users.
  - P2: Two GPUs (24–48 GB each). Split CV and LLM/VLM across GPUs, 8–16 concurrent users.
  - P3: Multi‑GPU. Horizontal scale with Ray or Kubernetes replicas of workers.
- Software Baseline: PyTorch 2.5+, CUDA 12.x, FlashAttention‑3, vLLM ≥0.5, TensorRT 10.x, FFmpeg/Decord, Mongo, FAISS.


Phase A – Offline Indexing Pipeline (test independently)
1) Decode & Segment
- Use Decord with NVDEC or PyAV + ffmpeg for decoding; for CPU fallback use PyAV only.
- Shot/Scene boundaries: PySceneDetect or TransNetV2 (small). Persist scenes to Mongo (start_ts, end_ts, mid_ts).
- Motion spikes: compute SSIM deltas on 224–320 px thumbnails (GPU). Mark peaks.
- Audio VAD/silence: webrtcvad + librosa energy; store (start_ts, end_ts, score).
Tests
- A.1: Time decode throughput fps; expect > 400 fps on 1080p with NVDEC (thumbnails path).
- A.2: Scenes count sanity; manual inspection on a 10‑min clip. Export PNGs for 10 sampled keyframes into /tmp.

2) Tiered Sampling
- Baseline 0.5–1 fps globally.
- Around scene cuts, motion peaks, and VAD segments: sample bursts at 4–8 fps for 2–5 s windows.
- Store mapping frame_id → timestamp, scene_id, window_id.
Tests
- A.3: Effective frame count reduction ≥50× vs raw.

3) Detection and Tracking
- Choose YOLOv10‑nano or RT‑DETR‑tiny; export to ONNX, build TensorRT engines for 512 and 640 input sizes.
- Run detections on sampled frames, track with ByteTrack/DeepSORT within windows.
- Persist events: {event_id, type, objects[], start_ts, end_ts, bboxes, track_ids} in Mongo.
Tests
- A.4: Detector throughput ≥ 200 fps on 640px, GPU utilization > 60%.

4) Embeddings & Index
- Compute embeddings for keyframes, object crops, and short audio chunks (if using audio): CLIP/SigLIP (vision), E5‑small/mini (text), or CLAP (audio).
- Build FAISS in‑mem index with IVFPQ (free). Persist raw vectors to disk and load to RAM at startup. Keep mapping id → Mongo doc.
Tests
- A.5: Search latency top‑k=8: < 20 ms on RAM‑resident index.

Deliverable: Ingestion CLI and notebook to visualize scenes, events, and index quality.


Phase B – VLM/LLM Services
1) vLLM Server
- Model: Llama‑3.1‑8B‑Instruct (P1) or 70B (P2/P3). Load with tensor parallel (multi‑GPU when present). Enable:
  - Paged attention, continuous batching, max_seq_len ≤ 4k.
  - Low precision: fp8/bfloat16 or int8 KV cache if supported.
- Test: Prompt latency first token < 200 ms; 50‑token decode < 700 ms.

2) VLM
- Model: Qwen2.5‑VL‑7B or LLaVA‑NeXT‑7B with 4–8 bit quantization (AutoAWQ/bitsandbytes) and FlashAttention.
- Batch encode the top‑k retrieved frames/crops per query (k≤4). Use 448–576 px short side, center‑crop or letterbox.
- Export any auxiliary encoders to TensorRT where possible.
- Test: Vision encode for k=4 in ≤ 150 ms.

3) CV Serving
- Run TensorRT engines under Triton or ONNXRuntime GPU if you prefer standalone processes. Warm up both 512 and 640 engines at boot.


Phase C – Orchestrator & Online Path
- FastAPI routes:
  - POST /api/query: {session_id, text, optional: event_filters}
  - GET /api/session/{id}: history, summaries, pinned events
- Pipeline at runtime:
  1) Parse query → intent and entity hints (fast regex or a tiny intent classifier).
  2) Retrieve events from FAISS with text embedding of the question. Also use keyword to filter by event types.
  3) Build a compact context: {top‑k event summaries + image crops (<=4) + timestamps}.
  4) Call VLM for visual grounding/verification across the k frames; feed results as structured facts.
  5) Call LLM (vLLM) to compose the final answer plus references to timestamps. Stream tokens to UI.
- Memory: For each session maintain structured memory in Mongo:
  - rolling_text (last 2–3 turns compressed), pinned_events[], and working set ids. Avoid dumping full transcripts.
Tests
- C.1: p95 end‑to‑end latency < 1s with warmed models.
- C.2: Token streaming visible in UI within 300 ms.


Phase D – Caching, Batching, and Tuning
- Response cache: key on (intent signature, top‑k ids). Hit ratio of 20–40% expected on common queries.
- vLLM batching: set max_batch_tokens and max_num_seqs to capture concurrency while controlling tail latency.
- VLM batching: stack frame tensors; prefer channels_last FP16, pre‑allocate tensor buffers.
- GPU memory: cap k, reduce image resolution, and crop aggressively if memory pressure rises.
- Safety: enforce k‑NN distance threshold to avoid irrelevant frames, fallback to transcript‑only answers if no good matches.


Phase E – Benchmarking & Reporting
- Metrics
  - Latency: Tret (FAISS), Tvencode (VLM), Tdec (LLM first_token + 50‑tokens), End‑to‑end.
  - Throughput: queries/sec at N={1,4,16}.
  - Utilization: GPU mem/SM, CPU, RAM.
- Tools: vLLM metrics endpoint, PyTorch profiler, nvidia‑smi dmon, custom timers.
- Scripts
  - ingest_video.py – produces scenes, events, FAISS, and Mongo docs.
  - query_bench.py – reads canned queries, reports p50/p95/p99.


Operational Notes
- Cold‑start: warm vLLM (2 prompts) and run 10 dummy batches for VLM + detectors to compile kernels.
- Resilience: persist FAISS + metadata; on restart load to RAM before serving traffic. Reject queries until warm.
- Privacy: all on‑prem; redact faces/names in UI if needed via detector masks.


Appendix – Parameter Defaults (P1)
- Global fps: 0.5; Burst fps: 6; Window: 3 s; k=4 frames;
- VLM input: 512 px short side; LLM: 8B; max new tokens: 128; temperature: 0.2;
- FAISS: IVFPQ, 8k coarse centroids, 64 subquantizers, nprobe 8.