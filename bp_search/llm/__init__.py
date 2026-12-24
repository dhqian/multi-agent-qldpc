"""LLM components: Worker (implements ideas), Curator (bookkeeper/moderator) and
ResearcherCouncil (three expert researchers).

Read/write permissions:
  * Worker     reads one idea + reference recipes + confirmed lessons; writes a new
               recipe + generator code
  * Researcher reads the digest only; all proposals go to the Curator, never
               directly into storage
  * Curator    reads the digest + contrast pairs; the only LLM that may write to the
               task queue / lesson library (the writes themselves are executed by the
               main loop: gm.write_lessons / scheduler.enqueue)
"""
from bp_search.llm.client import LLMClient  # noqa: F401
