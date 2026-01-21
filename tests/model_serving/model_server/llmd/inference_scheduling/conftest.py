"""Fixtures for LLMD Inference Scheduling tests."""

from typing import Generator

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.gateway import Gateway
from ocp_resources.llm_inference_service import LLMInferenceService
from ocp_resources.namespace import Namespace

from tests.model_serving.model_server.llmd.constants import LLMD_LIVENESS_PROBE
from utilities.constants import Timeout, ResourceLimits
from utilities.llmd_constants import ContainerImages
from utilities.llmd_utils import create_llmisvc


@pytest.fixture(scope="class")
def llmd_inference_scheduling_service(
    admin_client: DynamicClient,
    unprivileged_model_namespace: Namespace,
    llmd_gateway: Gateway,
) -> Generator[LLMInferenceService, None, None]:
    """
    LLMInferenceService for inference scheduling tests.

    Configuration:
    - 2 decode replicas for load distribution
    - Qwen3-0.6B model (small, fast for testing)
    - Scheduler enabled with load-aware balancing
    - GPU resources
    """
    with create_llmisvc(
        client=admin_client,
        name="llm-inference-scheduling",
        namespace=unprivileged_model_namespace.name,
        storage_uri="hf://Qwen/Qwen3-0.6B",
        model_name="Qwen/Qwen3-0.6B",
        replicas=2,
        container_resources={
            "limits": {
                "cpu": ResourceLimits.GPU.CPU_LIMIT,
                "memory": ResourceLimits.GPU.MEMORY_LIMIT,
                "nvidia.com/gpu": ResourceLimits.GPU.LIMIT,
            },
            "requests": {
                "cpu": ResourceLimits.GPU.CPU_REQUEST,
                "memory": ResourceLimits.GPU.MEMORY_REQUEST,
                "nvidia.com/gpu": ResourceLimits.GPU.REQUEST,
            },
        },
        enable_prefill_decode=False,
        disable_scheduler=False,
        liveness_probe=LLMD_LIVENESS_PROBE,
        wait=True,
        timeout=Timeout.TIMEOUT_15MIN,
    ) as llm_service:
        yield llm_service


