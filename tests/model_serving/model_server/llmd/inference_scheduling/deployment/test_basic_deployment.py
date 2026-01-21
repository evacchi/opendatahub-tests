"""Tests for basic LLMD Inference Scheduling deployment.

Validates the deployment structure described in the llm-d guide documentation:
- 2 workload pods
- 1 router-scheduler pod
- 1 gateway
- Basic inference functionality
"""

import pytest

from tests.model_serving.model_server.llmd.utils import (
    get_llmd_router_scheduler_pod,
    get_llmd_workload_pods,
    verify_gateway_status,
    verify_llm_service_status,
    verify_llmd_no_failed_pods,
)
from utilities.constants import Protocols
from utilities.llmd_utils import verify_inference_response_llmd
from utilities.manifests.qwen3_inference_scheduling import QWEN3_INFERENCE_SCHEDULING_CONFIG

pytestmark = [
    pytest.mark.llmd_gpu,
    pytest.mark.smoke,
]


@pytest.mark.parametrize(
    "unprivileged_model_namespace",
    [{"name": "llmd-inference-scheduling"}],
    indirect=True,
)
class TestInferenceSchedulingBasicDeployment:
    """Test basic deployment of inference scheduling with 2 replicas, gateway, and scheduler."""

    def test_basic_deployment(
        self,
        unprivileged_client,
        llmd_gateway,
        llmd_inference_scheduling_service,
    ):
        """Verify complete deployment stack: gateway + scheduler + 2 workload pods."""
        # Verify gateway is ready
        assert verify_gateway_status(llmd_gateway), "Gateway should be ready"

        # Verify LLMInferenceService is ready
        assert verify_llm_service_status(llmd_inference_scheduling_service)

        # Verify 2 workload pods are running
        workload_pods = get_llmd_workload_pods(
            client=unprivileged_client,
            llmisvc=llmd_inference_scheduling_service,
        )
        assert len(workload_pods) == 2, f"Expected 2 workload pods, got {len(workload_pods)}"

        # Verify router-scheduler pod is running
        router_pod = get_llmd_router_scheduler_pod(
            client=unprivileged_client,
            llmisvc=llmd_inference_scheduling_service,
        )
        assert router_pod is not None, "Router-scheduler pod should exist"

        # Verify no failed pods
        verify_llmd_no_failed_pods(
            client=unprivileged_client,
            llm_service=llmd_inference_scheduling_service,
        )

        # Verify basic inference works
        verify_inference_response_llmd(
            llm_service=llmd_inference_scheduling_service,
            inference_config=QWEN3_INFERENCE_SCHEDULING_CONFIG,
            inference_type="chat_completions",
            protocol=Protocols.HTTP,
            use_default_query=True,
            insecure=True,
            model_name="Qwen/Qwen3-0.6B",
        )
