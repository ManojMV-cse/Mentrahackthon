# Advanced Visual Understanding – Round 2 (Performance and Scale)

This repository contains a minimal FastAPI + React + Mongo template. This README adds a complete blueprint to take an already working Round 1 system (video event recognition, summarization, multi‑turn conversations) to Round 2 requirements focused on performance and scale using free/open-source components.

Note: The app in this repo is a scaffold. The plan below tells you exactly how to upgrade your Round 1 codebase to meet Round 2 SLAs while staying on free tiers/open source.


1) Project Overview (Round 2 Focus)
- Objective: Handle videos up to 120 minutes at 90 fps with sub‑1000 ms interactive query latency for visual questions and conversation turns.
- Constraints: Free credits only. Prefer on‑prem/self‑hosted open source. Optimize for single‑GPU (consumer 24 GB) and scale-out when more GPUs are available.
- Approach Summary:
  - Multi-stage pipeline with intelligent sampling and event-centric indexing to avoid processing 648,000 frames exhaustively.
  - Precompute scene/shot segments, motion peaks, audio VAD, and sparse keyframes; build a searchable index (vision + audio) for instant retrieval.
  - Use optimized inference stacks: TensorRT/ONNX Runtime for CV, vLLM for LLM, FlashAttention and quantization (4‑8 bit) on VLM/LLM.
  - Keep hot data on GPU, use paged attention and pre-batched inference; stream responses.


2) Architecture Diagram (Mermaid)
```mermaid
flowchart LR
  UI[Web UI / Chat + Query] -->|/api| API[FastAPI Orchestrator]
  API --> Sess[Session + Memory (Mongo)]
  API --> Cache[(Optional Redis / In‑proc Cache)]
  API -->|Vector Search| VS[FAISS (in‑mem) or Qdrant (self‑hosted)]
  API --> EVTQ[(Async Queue - optional NATS/Rabbit/Ray)]

  subgraph Offline/Background Precompute
    ING[Ingestor: FFmpeg/Decord + NVDEC] --> SEG[Shot/Scene Seg: PySceneDetect/TransNetV2]
    SEG --> MOT[Motion Peaks (GPU optical flow/SSIM deltas)]
    ING --> A[VAD/Audio Peaks (webrtcvad/librosa)]
    SEG --> KF[Keyframe Sampler (tiered fps)]
    KF --> DET[Detectors (YOLOv10n/RT-DETR-TensorRT)]
    DET --> TRK[Tracking (ByteTrack/DeepSORT)]
    KF --> EMB[Vision/Text Embeddings (CLIP/SigLIP)]
    A --> EMB
    EMB --> VS
    SEG --> META[(Mongo: events, timestamps, objects)]
  end

  subgraph Online Inference
    API --> RETR[Retriever]
    RETR -->|frames+events| VLM[VLM (Qwen2.5‑VL/LLaVA‑NeXT, 4‑8 bit, FlashAttn)]
    RETR -->|structured ctx| LLM[vLLM Server (e.g., Llama‑3.1‑8B/70B‑instruct)]
    VLM --> FUSE[Answer Fusion]
    LLM --> FUSE
    FUSE --> API
  end
```


3) Tech Stack Justification
- Ingestion & Video IO: FFmpeg + Decord/PyAV with NVDEC (zero‑copy to GPU) for high‑throughput decoding.
- Preprocessing: PySceneDetect or TransNetV2 for shot boundaries; webrtcvad/librosa for VAD; OpenCV‑CUDA or lightweight optical flow for motion detection.
- Detectors/Trackers: YOLOv10‑nano/TensorRT or RT‑DETR for real‑time detections; ByteTrack/DeepSORT for tracking to consolidate events.
- Embeddings: CLIP/SigLIP or E5‑V for multimodal retrieval (open-source). Store vectors in FAISS (in‑memory) for free-tier scale; Qdrant as optional container.
- VLM: Qwen2.5‑VL 7B or LLaVA‑NeXT 7B (quantized 4‑8 bit, FlashAttention 3) for on‑device visual Q/A over frames or crops.
- LLM: vLLM for Llama‑3.1‑8B/70B‑Instruct (choose profile by GPU). vLLM’s paged attention ensures high concurrency and stable latency.
- Serving: FastAPI gateway; optional NVIDIA Triton/ONNX Runtime/TensorRT backends for CV models; vLLM HTTP/gRPC for LLM; model workers behind the API.
- State: MongoDB for sessions, events metadata, and summaries; optional Redis for low‑latency cache (can be replaced by in‑proc LRU if no external service allowed).

Why these choices?
- They’re battle-tested for high‑throughput workloads and are free/open source. GPU‑friendly kernels (FlashAttention, TensorRT) reduce latency and memory.


4) Model Optimization (VLM/LLM/CV)
- Quantization: INT8/INT4 via AutoAWQ/GPTQ/bitsandbytes for VLM/LLM; post‑training quantization for detectors through TensorRT.
- FlashAttention‑3 + PyTorch 2.5 torch.compile for attention speedups; enable cudagraphs for stable shapes; set fused layernorm/rope kernels.
- vLLM: Use continuous batching, prefill/decoding split, GPU pinned memory; load models with low CPU offload. Keep sequence length small using retrieval‑first context.
- Vision: Export detectors to ONNX, build TensorRT engines per resolution bucket (e.g., 512, 640). Warm both engines at startup to avoid cold‑start.
- Multi‑GPU: Pipeline parallelism: dedicate GPU0 to VLM/LLM (vLLM), GPU1 to CV detectors; or run time‑sliced on a single GPU with strict priority queues.


5) Video Processing Strategy (120 min @ 90 fps)
- 648k frames cannot be fully analyzed online. Use a tiered sampler:
  1) Global sampler: 0.5–1 fps for global summaries and anchor frames.
  2) Event‑adaptive windows: around shot boundaries, motion spikes, and audio peaks sample 4–8 fps for short bursts.
  3) ROI crops (person/vehicle/object) at 8–15 fps but on 256–384 px crops, not full frames.
- Scene/shot detection gates all heavy work. Trackers consolidate object identities across time. Store only:
  - Keyframe ids, per‑event crops, bounding boxes, and embeddings.
  - Audio peak timestamps and transcript snippets (whisper-small/int8 optional if audio is used).
- Result: ~50–150× fewer pixels processed while preserving salient events.


6) Low‑Latency Online Path (< 1000 ms)
- Precompute index: All retrieval (FAISS/Qdrant) in RAM; return top‑k frames/crops in ~5–20 ms.
- Keep VLM/LLM warm: load at boot; first token within 50–200 ms. Stream tokens back to UI.
- Data transfer: Zero‑copy decode where possible; use pinned memory and page‑locked buffers for prefetch.
- Batching: Micro‑batch queries in vLLM; batch VLM vision encodes over top‑k frames (e.g., k≤4) as a single tensor batch.
- State mgmt: Maintain compact conversation memory (structured events + pointers) instead of dumping raw transcripts. Use Mongo + short textual memory + vector refs.
- Caching: Cache frequent answers keyed by (query intent, event ids). TTL 5–30 min.


7) Benchmarks & Reporting
- Latency metrics: Tquery_to_first_token, Ttopk_retrieval, TVLM_encode, TLLM_decode_50tkn, End‑to‑end (p95, p99).
- Throughput: queries/sec at concurrency N={1, 4, 16}.
- GPU Utilization: SM occupancy, memory (peak/avg), and HtoD/DtoH bandwidth. Use nvidia‑smi dmon + PyTorch profiler + vLLM metrics.
- Dataset: Use a public long video (e.g., lectures/sports). Provide a benchmark script to ingest, index, and run a canned query set.


8) Implementation Phases (Testable Steps)
- Phase A: Offline pipeline skeleton (decode → shots → keyframes) with timing logs. Validate on a 10‑min clip.
- Phase B: Add detectors (TensorRT) + tracker; index embeddings (FAISS). Validate retrieval latency (<20 ms) and event coverage.
- Phase C: Stand up vLLM + VLM. Confirm sub‑second first token on short prompts; test batch VLM over top‑k frames.
- Phase D: Orchestrator wiring (FastAPI routes); streaming responses; Mongo session memory.
- Phase E: Benchmarks + tuning (quantization, batch sizes, k, crop sizes). Report p95 latencies and throughput.

See docs/Round2_Plan.md for full step‑by‑step details and testing procedures.


9) Running the Current Scaffold
- Services are managed by supervisor (do not change ports or .env URLs):
  - Backend: 0.0.0.0:8001 (ingress expects /api prefix)
  - Frontend uses REACT_APP_BACKEND_URL from frontend/.env
  - MongoDB uses MONGO_URL from backend/.env
- Useful commands:
  - sudo supervisorctl status | restart backend | restart frontend | restart all


10) Deliverables Mapping
- Project Overview: Section 1
- Architecture Diagram: Section 2 (Mermaid)
- Tech Stack Justification: Section 3
- Performance Benchmarks Plan: Section 7
- Detailed Strategy/Phases: Sections 4–6, 8 and docs/Round2_Plan.md