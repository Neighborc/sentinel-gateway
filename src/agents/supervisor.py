"""The Supervisor Orchestrator (Component #3).

Centralized router that keeps frontier-model calls off the critical path for
trivial routing decisions:

  1. Parse the incoming instructions + inputs.
  2. Run a *rapid* classification pass, validated into a Pydantic model, to pick
     an intent. A cheap heuristic runs by default; a small structured-output LLM
     pass is the drop-in upgrade (see :meth:`Supervisor.classify`).
  3. Dynamically dispatch to a specialized function in ``sub_agents``.
  4. Synthesize the sub-agent results into clean Markdown, then hand back a
     streaming generator for the gateway to relay to the client.

For plain conversational turns the Supervisor reports ``passthrough`` and the
route streams straight from the resilient provider — no orchestration overhead.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

from src.agents.classifier import IntentClassification, classifier
from src.agents.sub_agents import SUB_AGENTS
from src.config import settings
from src.schemas import ChatCompletionRequest
from src.services.llm_provider import provider
from src.services.sse import SSE_DONE, sse_chunk, sse_stop


class Supervisor:
    """Routes a request to the right execution strategy."""

    async def classify(self, request: ChatCompletionRequest) -> IntentClassification:
        """Rapid intent classification (heuristic or cheap-model, per config).

        Delegates to the shared :data:`classifier`, which returns the same
        :class:`IntentClassification` whether it used the keyword heuristic or a
        structured-output LLM pass — so the routing below never changes.
        """
        return await classifier.classify(request)

    async def handle(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        """Classify, dispatch, and yield the response as an SSE byte stream."""
        classification = await self.classify(request)

        if classification.intent == "passthrough":
            # Nothing to orchestrate — stream directly from the resilient pool.
            async for chunk in provider.stream(request):
                yield chunk
            return

        agent = SUB_AGENTS[classification.intent]
        result = await agent.run(request)
        markdown = self._synthesize(classification, result)

        model = request.model or settings.primary_model
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        yield sse_chunk(markdown, model=model, response_id=response_id)
        yield sse_stop(model=model, response_id=response_id)
        yield SSE_DONE

    @staticmethod
    def _synthesize(classification: IntentClassification, result: str) -> str:
        """Fold sub-agent output into a single clean Markdown response."""
        return (
            f"> _Routed to **{classification.intent}** "
            f"(confidence {classification.confidence:.2f})._\n\n"
            f"{result}\n"
        )


supervisor = Supervisor()
