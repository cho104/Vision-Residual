"""Async load-balanced OpenAI-compatible client for persistent vLLM Qwen2.5-VL servers."""
import asyncio
import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image
import aiohttp


def encode_pil_base64(img: Image.Image, max_side: int = 1024, quality: int = 90) -> str:
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_path_base64(path: Union[str, Path], max_side: int = 1024) -> str:
    with Image.open(path) as im:
        return encode_pil_base64(im, max_side=max_side)


class VLLMPoolClient:
    """Round-robin + semaphore-throttled async client across multiple vLLM HTTP servers."""

    def __init__(
        self,
        ports: List[int],
        model_name: str,
        max_concurrent_per_server: int = 16,
        timeout_sec: int = 180,
    ):
        self.base_urls = [f"http://127.0.0.1:{p}/v1/chat/completions" for p in ports]
        self.health_urls = [f"http://127.0.0.1:{p}/health" for p in ports]
        self.model_name = model_name
        self.sems = [asyncio.Semaphore(max_concurrent_per_server) for _ in ports]
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)

    async def wait_ready(self, max_wait_sec: int = 300):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as sess:
            for elapsed in range(0, max_wait_sec, 2):
                ok = True
                for url in self.health_urls:
                    try:
                        async with sess.get(url) as resp:
                            if resp.status != 200:
                                ok = False
                                break
                    except Exception:
                        ok = False
                        break
                if ok:
                    return
                await asyncio.sleep(2)
        raise RuntimeError(f"vLLM servers not ready after {max_wait_sec}s: {self.health_urls}")

    async def _one_request(
        self,
        sess: aiohttp.ClientSession,
        idx: int,
        messages: List[Dict],
        max_tokens: int,
        temperature: float,
    ) -> str:
        srv_idx = idx % len(self.base_urls)
        url = self.base_urls[srv_idx]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9 if temperature > 0 else 1.0,
        }
        async with self.sems[srv_idx]:
            for attempt in range(3):
                try:
                    async with sess.post(url, json=payload) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            return data["choices"][0]["message"]["content"].strip()
                        txt = await resp.text()
                        if attempt == 2:
                            raise RuntimeError(f"HTTP {resp.status} from {url}: {txt[:300]}")
                except Exception as e:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.0 * (attempt + 1))
        return ""

    async def generate_batch(
        self,
        requests: List[List[Dict]],
        max_tokens: int = 384,
        temperature: float = 0.0,
    ) -> List[str]:
        connector = aiohttp.TCPConnector(limit=len(self.base_urls) * 32)
        async with aiohttp.ClientSession(timeout=self.timeout, connector=connector) as sess:
            tasks = [
                self._one_request(sess, i, msgs, max_tokens=max_tokens, temperature=temperature)
                for i, msgs in enumerate(requests)
            ]
            return await asyncio.gather(*tasks)


def build_vlm_messages(prompt: str, images_b64: List[str], system_prompt: Optional[str] = None) -> List[Dict]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}} for b64 in images_b64]
    content.append({"type": "text", "text": prompt})
    msgs.append({"role": "user", "content": content})
    return msgs
