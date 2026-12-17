from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from agent_fullspec.config import Settings
from agent_fullspec.workflows import (
    AgentActionWorkflow,
    check_ontology_and_deps,
    check_opa_policy,
    commit_idempotent_action,
    draft_llm_proposal,
    retrieve_rag_context,
)


async def connect_temporal(settings: Settings) -> Client:
    return await Client.connect(
        settings.temporal_target,
        data_converter=pydantic_data_converter,
    )


def create_worker(client: Client, settings: Settings, executor: ThreadPoolExecutor) -> Worker:
    return Worker(
        client,
        task_queue=settings.temporal_task_queue,
        workflows=[AgentActionWorkflow],
        activities=[
            check_ontology_and_deps,
            retrieve_rag_context,
            draft_llm_proposal,
            check_opa_policy,
            commit_idempotent_action,
        ],
        activity_executor=executor,
    )
