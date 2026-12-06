"""AI backgrounds for the code-drawn ANIMATION (the stick figure + Visual Engine objects): only the BACKDROP is an
AI picture; the figure, the objects, all motion and all text are still drawn by code.

v2: when the AI object picker describes a SETTING for the topic ("a race track with grandstands..."), the background
shows that place instead (one picture per setting, cached on disk); the domain picture is the fallback.
One picture per topic DOMAIN (economy, sleep, nature, ...) with a FIXED prompt, so it is made once and then reused
by every later video of that domain (disk cache). The picture changes a little per video and per scene by code
only (kits.ai_backdrop: crop position, mirror, tint towards the scene's accent colour) - no new request.

  BACKDROP_SCENES  domain -> what the background shows (people-free, no writing, a plain ground strip at the bottom)
  BackdropService  get(domain) -> PIL image or None. Disk cache, one try per domain per video, circuit breaker after
                   two failures in a row. Never raises: a failure keeps the code-drawn backdrop.
  The folder provider (modules/ai/images.FolderImages) also works: put your own picture as backdrop_<domain>.png.

ASSUMPTIONS (our own choices, not measured): the scene descriptions and the style sentence.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Optional

from PIL import Image

from modules.ai.images import ImageProvider
from modules.ai.net import AIError

VERSION = 2                                   # bump to make every domain picture again (new prompts)
STYLE = ("simple flat 2D vector background illustration for an animated explainer video, wide 16:9 landscape, "
         "soft muted pastel colors, low detail and low contrast, the middle of the picture is calm and mostly empty, "
         "a flat plain ground strip across the whole bottom, seen from the side at eye level with a straight horizontal "
         "horizon, no people, no animals, no characters, no vehicles")
NEGATIVE = ("no text, no letters, no numbers, no signs, no logos, no watermark, no aerial view, no top-down view, "
            "no bird's-eye view, no isometric view")
BACKDROP_SCENES = {
    "economy": "a calm modern city skyline with simple low buildings with plain walls, a few round trees, warm morning light",
    "sleep": "a peaceful night landscape with soft rolling hills, a few distant houses with warm windows, gentle clouds and stars",
    "nature": "a sunny meadow with soft rolling hills, a forest edge far away and a blue sky with soft clouds",
    "space": "deep space with a soft purple nebula, scattered stars and a small distant planet",
    "weather": "a city skyline under a big cloudy grey-blue sky, soft light rain far in the distance",
    "tech": "a calm futuristic city skyline at dusk with softly glowing windows",
    "transport": "an empty open highway curving through gentle green hills, a few roadside trees, distant mountains and a clear sky",
    "generic": "a soft abstract landscape with gentle hills, a few round trees and a light sky",
}


def backdrop_prompt(domain: str, setting: str = "") -> str:
    """setting: a people-free place for THIS topic (AI object picker, already cleaned); else the domain's scene."""
    scene = setting.strip() or BACKDROP_SCENES.get(domain, BACKDROP_SCENES["generic"])
    return f"{scene}. {STYLE}. {NEGATIVE}."


class BackdropService:
    """`get(domain)` -> RGB PIL image or None. Never raises."""

    MAX_FAILS_IN_A_ROW = 2

    def __init__(self, provider: ImageProvider, cache_dir: Path, size: tuple[int, int] = (1024, 576)):
        self.provider, self.cache_dir, self.size = provider, Path(cache_dir), size
        self.used: dict[str, str] = {}           # domain -> "cache" | "memory" | provider name
        self.errors: list[str] = []
        self._mem: dict[str, Optional[Image.Image]] = {}
        self._fails = 0

    def _path(self, prompt: str) -> Path:
        h = hashlib.sha1(f"backdrop|{VERSION}|{self.provider.name}|{prompt}".encode()).hexdigest()[:16]
        return self.cache_dir / f"backdrop_{h}.png"

    def get(self, domain: str, setting: str = "") -> Optional[Image.Image]:
        """setting (v2): a background for THIS topic (cached on disk by its prompt, so a topic that comes back reuses
        it). When it cannot be made, the domain's shared picture is used instead."""
        if setting:
            img = self._get(f"{domain}:{setting}", backdrop_prompt(domain, setting))
            if img is not None:
                return img
        return self._get(domain, backdrop_prompt(domain))

    def _get(self, label: str, prompt: str) -> Optional[Image.Image]:
        if label in self._mem:                   # one try per picture: a failed one is not asked again
            if self._mem[label] is not None:
                self.used[label] = "memory"
            return self._mem[label]
        img = self._fetch(label, prompt)
        self._mem[label] = img
        return img

    def _fetch(self, domain: str, prompt: str) -> Optional[Image.Image]:
        cached = self._path(prompt)
        try:
            if self.provider.online and cached.is_file():
                self.used[domain] = "cache"
                return Image.open(cached).convert("RGB")
            if self.provider.online and self._fails >= self.MAX_FAILS_IN_A_ROW:
                self.errors.append(f"{domain}: skipped (provider failed twice in a row)")
                return None
            data = self.provider.fetch(f"backdrop_{domain.split(':')[0]}", prompt, self.size, 11)
        except AIError as exc:
            if not exc.content_filtered:
                self._fails += 1
            self.errors.append(f"{domain}: {exc}")
            return None
        except Exception as exc:                 # never stop the video for a background
            self._fails += 1
            self.errors.append(f"{domain}: {exc}")
            return None
        if data is None:
            self.errors.append(f"{domain}: no background picture available")
            return None
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as exc:
            self._fails += 1
            self.errors.append(f"{domain}: unreadable picture ({exc})")
            return None
        if min(img.size) < 256:
            self.errors.append(f"{domain}: picture too small ({img.size[0]}x{img.size[1]})")
            return None
        self._fails = 0
        if self.provider.online:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            img.save(cached)
        self.used[domain] = getattr(self.provider, "last", self.provider.name)
        return img

    def summary(self) -> dict:
        return {"provider": self.provider.name, "online": self.provider.online, "domains": dict(self.used),
                "errors": list(self.errors)}
