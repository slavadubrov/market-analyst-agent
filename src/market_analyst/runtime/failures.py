"""Two kinds of failure: one is worth another attempt, the other is not.

A node that raises leaves the run open. The checkpoint still names this node as
the next one, so ``--resume`` or the next delivery of the job repeats only this
node. A node that returns ``{"error": ...}`` ends the run, because its input is
saved with the run and would fail again.
"""


class StepFailed(RuntimeError):
    """A model or a tool failed. Another attempt repeats this step."""


class RunFailed(RuntimeError):
    """The run ended with a saved error. Another attempt returns the same error."""


class RunRefused(ValueError):
    """The request does not fit the saved run with this thread ID."""
