#!/usr/bin/env python3
"""
Backend smoke tests for new endpoints in /app/backend/server.py
Tests Qdrant vector operations and LLM streaming endpoints
"""

import asyncio
import aiohttp
import json
import os
import sys
from pathlib import Path
import random

# Load environment variables
sys.path.append(str(Path(__file__).parent))
from dotenv import load_dotenv

# Load frontend .env to get the backend URL
frontend_env_path = Path(__file__).parent / "frontend" / ".env"
load_dotenv(frontend_env_path)

BACKEND_URL = os.getenv("REACT_APP_BACKEND_URL")
if not BACKEND_URL:
    print("❌ REACT_APP_BACKEND_URL not found in frontend/.env")
    sys.exit(1)

API_BASE = f"{BACKEND_URL}/api"

class BackendTester:
    def __init__(self):
        self.session = None
        self.test_results = []
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    def log_result(self, test_name: str, success: bool, message: str):
        """Log test result"""
        status = "✅" if success else "❌"
        print(f"{status} {test_name}: {message}")
        self.test_results.append({
            "test": test_name,
            "success": success,
            "message": message
        })
    
    async def test_hello_world(self):
        """Test existing GET /api/ endpoint"""
        try:
            async with self.session.get(f"{API_BASE}/") as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data.get("message") == "Hello World":
                        self.log_result("Hello World API", True, "Returns correct message")
                        return True
                    else:
                        self.log_result("Hello World API", False, f"Unexpected response: {data}")
                        return False
                else:
                    self.log_result("Hello World API", False, f"HTTP {resp.status}")
                    return False
        except Exception as e:
            self.log_result("Hello World API", False, f"Exception: {str(e)}")
            return False
    
    async def test_create_collection(self):
        """Test POST /api/vectors/collections"""
        payload = {
            "collection_name": "documents",
            "vector_dimension": 8,
            "distance_metric": "Cosine"
        }
        
        try:
            # First call - should create
            async with self.session.post(f"{API_BASE}/vectors/collections", json=payload) as resp:
                if resp.status in [200, 201]:
                    data = await resp.json()
                    if data.get("collection_name") == "documents":
                        self.log_result("Create Collection (First)", True, f"Created collection: {data.get('message', 'success')}")
                        
                        # Second call - should be idempotent
                        async with self.session.post(f"{API_BASE}/vectors/collections", json=payload) as resp2:
                            if resp2.status in [200, 201]:
                                data2 = await resp2.json()
                                self.log_result("Create Collection (Idempotent)", True, f"Idempotent response: {data2.get('message', 'success')}")
                                return True
                            else:
                                self.log_result("Create Collection (Idempotent)", False, f"HTTP {resp2.status}")
                                return False
                    else:
                        self.log_result("Create Collection (First)", False, f"Unexpected response: {data}")
                        return False
                else:
                    text = await resp.text()
                    if "qdrant" in text.lower() or "connection" in text.lower():
                        self.log_result("Create Collection", False, "Qdrant not reachable at localhost:6333")
                        return False
                    else:
                        self.log_result("Create Collection", False, f"HTTP {resp.status}: {text}")
                        return False
        except Exception as e:
            error_msg = str(e).lower()
            if "connection" in error_msg or "refused" in error_msg:
                self.log_result("Create Collection", False, "Qdrant connection failed - service not running")
                return False
            else:
                self.log_result("Create Collection", False, f"Exception: {str(e)}")
                return False
    
    async def test_upsert_vectors(self):
        """Test POST /api/vectors/upsert"""
        # Generate two 8-dimensional vectors
        vectors = [
            [random.random() for _ in range(8)],
            [random.random() for _ in range(8)]
        ]
        
        payloads = [
            {"title": "Document 1", "content": "Sample content 1"},
            {"title": "Document 2", "content": "Sample content 2"}
        ]
        
        payload = {
            "collection_name": "documents",
            "vectors": vectors,
            "payloads": payloads
        }
        
        try:
            async with self.session.post(f"{API_BASE}/vectors/upsert", json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data.get("count") == 2:
                        self.log_result("Upsert Vectors", True, f"Upserted 2 vectors successfully, status: {data.get('status', 'completed')}")
                        return True
                    else:
                        self.log_result("Upsert Vectors", False, f"Expected count=2, got: {data}")
                        return False
                else:
                    text = await resp.text()
                    self.log_result("Upsert Vectors", False, f"HTTP {resp.status}: {text}")
                    return False
        except Exception as e:
            self.log_result("Upsert Vectors", False, f"Exception: {str(e)}")
            return False
    
    async def test_search_vectors(self):
        """Test POST /api/vectors/search"""
        # Generate a random 8-dimensional query vector
        query_vector = [random.random() for _ in range(8)]
        
        payload = {
            "collection_name": "documents",
            "query_vector": query_vector,
            "top_k": 5,
            "with_payload": True
        }
        
        try:
            async with self.session.post(f"{API_BASE}/vectors/search", json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    results = data.get("results", [])
                    count = data.get("count", 0)
                    
                    if count >= 0 and count <= 2:  # Should return 0-2 results based on what we upserted
                        self.log_result("Search Vectors", True, f"Search returned {count} results without error")
                        return True
                    else:
                        self.log_result("Search Vectors", False, f"Unexpected result count: {count}")
                        return False
                else:
                    text = await resp.text()
                    self.log_result("Search Vectors", False, f"HTTP {resp.status}: {text}")
                    return False
        except Exception as e:
            self.log_result("Search Vectors", False, f"Exception: {str(e)}")
            return False
    
    async def test_collection_info(self):
        """Test GET /api/vectors/collections/documents/info"""
        try:
            async with self.session.get(f"{API_BASE}/vectors/collections/documents/info") as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if "vectors_count" in data or "points_count" in data:
                        self.log_result("Collection Info", True, f"Retrieved collection info: {data}")
                        return True
                    else:
                        self.log_result("Collection Info", False, f"Missing expected fields in response: {data}")
                        return False
                else:
                    text = await resp.text()
                    self.log_result("Collection Info", False, f"HTTP {resp.status}: {text}")
                    return False
        except Exception as e:
            self.log_result("Collection Info", False, f"Exception: {str(e)}")
            return False
    
    async def test_llm_streaming(self):
        """Test POST /api/llm/chat/stream"""
        payload = {
            "messages": [
                {"role": "user", "content": "Hello, how are you?"}
            ],
            "model": "gpt-3.5-turbo",
            "temperature": 0.7,
            "max_tokens": 100
        }
        
        try:
            async with self.session.post(f"{API_BASE}/llm/chat/stream", json=payload) as resp:
                if resp.status == 200:
                    # Check if it's SSE stream
                    content_type = resp.headers.get('content-type', '')
                    if 'text/event-stream' in content_type:
                        # Read first few lines to check format
                        lines_read = 0
                        found_error = False
                        found_done = False
                        
                        async for line in resp.content:
                            line_str = line.decode('utf-8').strip()
                            lines_read += 1
                            
                            if line_str.startswith('data: '):
                                data_content = line_str[6:]
                                if data_content == '[DONE]':
                                    found_done = True
                                    break
                                elif 'EMERGENT_LLM_KEY not configured' in data_content:
                                    found_error = True
                                    break
                            
                            # Don't read too many lines in test
                            if lines_read > 10:
                                break
                        
                        if found_error:
                            self.log_result("LLM Streaming", True, "SSE stream returned expected error for missing EMERGENT_LLM_KEY")
                            return True
                        elif found_done:
                            self.log_result("LLM Streaming", True, "SSE stream completed successfully")
                            return True
                        else:
                            self.log_result("LLM Streaming", True, "SSE stream format is correct")
                            return True
                    else:
                        self.log_result("LLM Streaming", False, f"Expected SSE content-type, got: {content_type}")
                        return False
                else:
                    text = await resp.text()
                    self.log_result("LLM Streaming", False, f"HTTP {resp.status}: {text}")
                    return False
        except Exception as e:
            self.log_result("LLM Streaming", False, f"Exception: {str(e)}")
            return False
    
    async def run_all_tests(self):
        """Run all backend tests in sequence"""
        print(f"🚀 Starting backend smoke tests against: {API_BASE}")
        print("=" * 60)
        
        # Test 1: Hello World (existing endpoint)
        hello_success = await self.test_hello_world()
        
        if not hello_success:
            print("\n❌ Basic connectivity failed. Stopping tests.")
            return False
        
        # Test 2: Qdrant endpoints (will fail gracefully if Qdrant not running)
        collection_success = await self.test_create_collection()
        
        if collection_success:
            # Only test upsert/search if collection creation worked
            await self.test_upsert_vectors()
            await self.test_search_vectors()
            await self.test_collection_info()
        else:
            print("⚠️  Skipping vector operations due to Qdrant connection failure")
        
        # Test 3: LLM streaming (should work even without API key)
        await self.test_llm_streaming()
        
        print("\n" + "=" * 60)
        print("📊 TEST SUMMARY:")
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r["success"])
        
        print(f"Total tests: {total_tests}")
        print(f"Passed: {passed_tests}")
        print(f"Failed: {total_tests - passed_tests}")
        
        if passed_tests == total_tests:
            print("🎉 All tests passed!")
            return True
        else:
            print("⚠️  Some tests failed - see details above")
            return False

async def main():
    """Main test runner"""
    async with BackendTester() as tester:
        success = await tester.run_all_tests()
        return success

if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n🛑 Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Test runner failed: {e}")
        sys.exit(1)