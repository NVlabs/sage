# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""URLs of the asset-generation services (TRELLIS image-to-3D, FLUX texture images).

Set them in the repo-root ``.env`` (see ``.env.example``), as environment variables,
or (legacy) in ``server/key.json``::

    TRELLIS_SERVER_URL=http://<host>:<port>
    FLUX_SERVER_URL=http://<host>:<port>

LLM / VLM models and API keys are configured separately, in ``configs/models.json``
and provider environment variables (see ``sage_llm``).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sage_llm.config import load_env_file  # noqa: E402

load_env_file()

_KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "key.json")
_file = {}
if os.path.exists(_KEY_FILE):
    with open(_KEY_FILE) as f:
        _file = json.load(f)


def _setting(name: str, default: str) -> str:
    return os.environ.get(name) or _file.get(name) or default


SERVER_URL = _setting("TRELLIS_SERVER_URL", "http://localhost:8080")
FLUX_SERVER_URL = _setting("FLUX_SERVER_URL", "http://localhost:8081")

print(f"TRELLIS server: {SERVER_URL} | FLUX server: {FLUX_SERVER_URL}", file=sys.stderr)
