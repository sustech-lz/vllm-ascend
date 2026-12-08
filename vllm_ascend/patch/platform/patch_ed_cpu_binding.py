# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Pin co-located E/D HTTP processes after vLLM starts their engine workers."""

import os
import sys
from functools import wraps


def _install_frontend_hook() -> None:
    entry = sys.modules.get("vllm.entrypoints.launchers.api_server.entry")
    build_and_serve = getattr(entry, "build_and_serve", None)
    if build_and_serve is None:
        return

    @wraps(build_and_serve)
    async def serve_with_ed_affinity(engine_client, *args, **kwargs):
        vllm_config = getattr(engine_client, "vllm_config", None)
        additional_config = getattr(vllm_config, "additional_config", None) or {}
        if additional_config.get("cpu_binding_shared_npus"):
            from vllm.logger import logger

            from vllm_ascend.ascend_config import init_ascend_config
            from vllm_ascend.cpu_binding import CpuAlloc, ed_frontend_cpu_mask

            shared_npu_ids = init_ascend_config(vllm_config).cpu_binding_shared_npus
            encoder_only = vllm_config.is_mm_encoder_only
            cpus = ed_frontend_cpu_mask(shared_npu_ids, encoder_only=encoder_only)
            CpuAlloc.bind(str(os.getpid()), cpus, bind_sub_thread=True)
            logger.info(
                "[cpu_bind_ed_frontend] role=%s npus=%s cpus=%s", "E" if encoder_only else "D", shared_npu_ids, cpus
            )
        return await build_and_serve(engine_client, *args, **kwargs)

    entry.build_and_serve = serve_with_ed_affinity


_install_frontend_hook()
