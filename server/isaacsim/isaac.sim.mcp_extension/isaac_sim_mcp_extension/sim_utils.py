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
import omni
from pxr import Gf, Usd, UsdGeom, Vt, UsdPhysics, PhysxSchema, UsdUtils
import numpy as np

def get_prim(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return None
    return prim

def get_all_prim_paths(ids):
    # Get all prim paths in the stage

    prim_paths = [f"/World/{id}" for id in ids]
    return prim_paths

def get_all_prims_with_paths(ids):
    # implement this function to get all prims in the stage
    prim_paths = get_all_prim_paths(ids)
    prims = []
    for prim_path in prim_paths:
        prim = get_prim(prim_path)
        prims.append(prim)
    return prims, prim_paths

def get_all_prims_with_prim_paths(prim_paths):
    # implement this function to get all prims in the stage
    prims = []
    for prim_path in prim_paths:
        prim = get_prim(prim_path)
        assert prim is not None, f"Prim at path {prim_path} is not valid."
        prims.append(prim)
    return prims


# Helper function to extract position and orientation from the transformation matrix
