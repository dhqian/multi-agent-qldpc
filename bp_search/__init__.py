"""bp_search — automated search framework for balanced-product (BP) code families.

Seven components in two groups.

Deterministic code components (reproducible, no LLM):
  * GraphManager  — search graph + MAP-Elites archive + digest + control pairs  (graph_manager.py)
  * Scheduler     — task selection (weighted sampling) + credit back-propagation + tag statistics  (scheduler.py)
  * Repair        — recipe validity audit + degeneracy guard + coupling repair  (repair.py)
  * Evaluator     — fixed scoring (via qec_score); looks only at the matrices  (evaluator.py)

LLM components (bp_search.llm):
  * Workers            — idea + reference recipe -> new recipe + generator code
  * Curator            — sole bookkeeper: distils lessons, maintains the lesson library / task queue
  * ResearcherCouncil  — three experts: independent proposals + cross-critique

The main loop (main_loop.py) wires them together in an event-driven way; run_search.py is
the CLI entry point.

Core invariant: the LLMs only edit recipes (Sigma_BP + build(t) source code). The matrices
are always produced by fixed code (construction.assemble), and evaluation looks only at the
generated H_X, H_Z.
"""

__version__ = "0.1.0"
