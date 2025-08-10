from fastapi import FastAPI, APIRouter, HTTPException, BackgroundTasks
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, AsyncGenerator
import uuid
from datetime import datetime

# External services
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
    HnswConfig,
    OptimizersConfig,
)
import httpx
import numpy as np

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Qdrant connection settings
QDRANT_HOST = os.environ.get('QDRANT_HOST', 'localhost')
QDRANT_PORT = int(os.environ.get('QDRANT_PORT', '6333'))
QDRANT_API_KEY = os.environ.get('QDRANT_API_KEY') or None

# LLM settings
EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY')
EMERGENT_BASE_URL = os.environ.get('EMERGENT_BASE_URL', 'https://api.emergentintegrations.com')

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# ----------------------
# Models
# ----------------------
class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

class CollectionCreateRequest(BaseModel):
    collection_name: str
    vector_dimension: int = 1536
    distance_metric: str = "Cosine"  # Cosine | Dot | Euclidean

class VectorUpsertRequest(BaseModel):
    collection_name: str
    vectors: List[List[float]]
    payloads: List[Dict[str, Any]]
    ids: Optional[List[str]] = None

class VectorSearchRequest(BaseModel):
    collection_name: str
    query_vector: List[float]
    top_k: int = 10
    score_threshold: Optional[float] = None
    payload_filter: Optional[Dict[str, Any]] = None
    with_payload: bool = True
    with_vectors: bool = False

class IngestRequest(BaseModel):
    video_id: str
    video_url: Optional[str] = None

class IngestStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    message: Optional[str] = None

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 1000

class ContextualChatRequest(BaseModel):
    query: str
    collection_name: str = "documents"
    top_k: int = 5
    system_prompt: Optional[str] = None
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7


# ----------------------
# Initialize external clients
# ----------------------
qdrant_client: Optional[AsyncQdrantClient] = None
httpx_client: Optional[httpx.AsyncClient] = None

async def get_qdrant() -> AsyncQdrantClient:
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = AsyncQdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            api_key=QDRANT_API_KEY,
            timeout=30.0,
            prefer_grpc=False,  # Use HTTP instead of gRPC
        )
        # sanity check
        try:
            await qdrant_client.get_collections()
        except Exception as e:
            # If Qdrant is not available, raise a more descriptive error
            raise HTTPException(status_code=503, detail=f"Qdrant service unavailable: {str(e)}")
    return qdrant_client

async def get_httpx() -> httpx.AsyncClient:
    global httpx_client
    if httpx_client is None:
        headers = {
            "Authorization": f"Bearer {EMERGENT_LLM_KEY}" if EMERGENT_LLM_KEY else "",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        httpx_client = httpx.AsyncClient(base_url=EMERGENT_BASE_URL, headers=headers, timeout=httpx.Timeout(10.0, read=300.0))
    return httpx_client


# ----------------------
# Routes
# ----------------------
@api_router.get("/")
async def root():
    return {"message": "Hello World"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.model_dump())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# ---- Ingest skeleton (Phase A) ----
@api_router.post("/ingest", response_model=IngestStatusResponse)
async def start_ingest(req: IngestRequest):
    job_id = str(uuid.uuid4())
    await db.ingest_jobs.insert_one({
        "_id": job_id,
        "video_id": req.video_id,
        "video_url": req.video_url,
        "status": "queued",
        "progress": 0.0,
        "created_at": datetime.utcnow(),
    })
    return IngestStatusResponse(job_id=job_id, status="queued", progress=0.0)

@api_router.get("/ingest/status", response_model=IngestStatusResponse)
async def ingest_status(job_id: str):
    job = await db.ingest_jobs.find_one({"_id": job_id})
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return IngestStatusResponse(job_id=job_id, status=job.get("status", "unknown"), progress=float(job.get("progress", 0.0)), message=job.get("message"))

# ---- Qdrant vector ops (Phase B) ----
@api_router.post("/vectors/collections")
async def create_collection(req: CollectionCreateRequest):
    distance_map = {
        "Cosine": Distance.COSINE,
        "Dot": Distance.DOT,
        "Euclidean": Distance.EUCLID,
    }
    if req.distance_metric not in distance_map:
        raise HTTPException(status_code=400, detail="invalid distance metric")
    qc = await get_qdrant()

    # If exists, return ok
    cols = await qc.get_collections()
    if any(c.name == req.collection_name for c in cols.collections):
        return {"message": "exists", "collection_name": req.collection_name}

    await qc.create_collection(
        collection_name=req.collection_name,
        vectors_config=VectorParams(
            size=req.vector_dimension,
            distance=distance_map[req.distance_metric],
            hnsw_config=HnswConfig(m=16, ef_construct=200, full_scan_threshold=10000, max_indexing_threads=0, on_disk=False),
        ),
        optimizers_config=OptimizersConfig(
            deleted_threshold=0.2,
            vacuum_min_vector_number=1000,
            default_segment_number=0,
            max_segment_size=None,
            memmap_threshold=None,
            indexing_threshold=20000,
            flush_interval_sec=5,
            max_optimization_threads=1,
        ),
    )
    return {"message": "created", "collection_name": req.collection_name}

@api_router.post("/vectors/upsert")
async def upsert_vectors(req: VectorUpsertRequest, background: BackgroundTasks):
    if len(req.vectors) != len(req.payloads):
        raise HTTPException(status_code=400, detail="vectors and payloads length mismatch")
    qc = await get_qdrant()

    ids = req.ids or [str(uuid.uuid4()) for _ in req.vectors]

    points = []
    for i, (vec, payload) in enumerate(zip(req.vectors, req.payloads)):
        if not isinstance(vec, list) or not all(isinstance(x, (int, float)) for x in vec):
            raise HTTPException(status_code=400, detail=f"invalid vector at index {i}")
        enhanced_payload = {
            **payload,
            "created_at": datetime.utcnow().isoformat(),
            "vector_norm": float(np.linalg.norm(np.array(vec, dtype=np.float32))),
        }
        points.append(PointStruct(id=ids[i], vector=vec, payload=enhanced_payload))

    result = await qc.upsert(collection_name=req.collection_name, points=points, wait=True)

    # log to Mongo
    background.add_task(db.operation_logs.insert_one, {
        "operation": "upsert",
        "collection_name": req.collection_name,
        "count": len(points),
        "timestamp": datetime.utcnow(),
    })

    return {"status": getattr(result, 'status', 'completed'), "count": len(points)}

@api_router.post("/vectors/search")
async def search_vectors(req: VectorSearchRequest, background: BackgroundTasks):
    qc = await get_qdrant()
    q_filter = None
    if req.payload_filter:
        conditions = []
        for k, v in req.payload_filter.items():
            if isinstance(v, str):
                conditions.append(FieldCondition(key=k, match=MatchValue(value=v)))
            elif isinstance(v, (int, float)):
                conditions.append(FieldCondition(key=k, range=Range(gte=v)))
        if conditions:
            q_filter = Filter(must=conditions)

    hits = await qc.search(
        collection_name=req.collection_name,
        query_vector=req.query_vector,
        limit=req.top_k,
        score_threshold=req.score_threshold,
        query_filter=q_filter,
        with_payload=req.with_payload,
        with_vectors=req.with_vectors,
    )

    results = []
    for h in hits:
        item = {"id": h.id, "score": float(h.score)}
        if req.with_payload:
            item["payload"] = h.payload
        if req.with_vectors and hasattr(h, 'vector') and h.vector is not None:
            item["vector"] = h.vector
        results.append(item)

    background.add_task(db.operation_logs.insert_one, {
        "operation": "search",
        "collection_name": req.collection_name,
        "count": len(results),
        "timestamp": datetime.utcnow(),
    })

    return {"results": results, "count": len(results)}

@api_router.get("/vectors/collections/{collection_name}/info")
async def collection_info(collection_name: str):
    qc = await get_qdrant()
    try:
        info = await qc.get_collection(collection_name)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {
        "status": getattr(info, 'status', None),
        "vectors_count": getattr(info, 'vectors_count', None),
        "points_count": getattr(info, 'points_count', None),
    }


# ---- LLM streaming (Phase C; requires EMERGENT_LLM_KEY) ----
async def llm_stream(messages: List[Dict[str, str]], model: str, temperature: float, max_tokens: int) -> AsyncGenerator[str, None]:
    if not EMERGENT_LLM_KEY:
        # No mocking without user approval; return error as SSE line
        yield "data: {\"error\": \"EMERGENT_LLM_KEY not configured\"}\n\n"
        yield "data: [DONE]\n\n"
        return
    client = await get_httpx()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    try:
        async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                text = await resp.aread()
                yield f"data: {{\"error\": \"{resp.status_code}: {text.decode('utf-8', 'ignore')}\"}}\n\n"
                yield "data: [DONE]\n\n"
                return
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    line = line[6:]
                if line == "[DONE]":
                    break
                # pass through as SSE data with minimal parsing
                yield f"data: {line}\n\n"
    except Exception as e:
        yield f"data: {{\"error\": \"{str(e)}\"}}\n\n"
    finally:
        yield "data: [DONE]\n\n"

from fastapi.responses import StreamingResponse

@api_router.post("/llm/chat/stream")
async def chat_stream(req: ChatRequest):
    return StreamingResponse(
        llm_stream(req.messages, req.model, req.temperature, req.max_tokens),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    if httpx_client:
        await httpx_client.aclose()
    client.close()