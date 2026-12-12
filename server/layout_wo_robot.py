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
"""SAGE layout MCP server for single rooms from a text description (the default server).

All its code is shared with the other layout servers and lives in layout_core.py."""
import layout_core as core  # noqa: F401
from layout_core import *  # noqa: F401,F403  (keeps this module's public names)
from layout_core import mcp

if __name__ == "__main__":
    # Clients should prefer server/mcp_stdio.py, which keeps stdout clean for the protocol.
    mcp.run(transport="stdio")
