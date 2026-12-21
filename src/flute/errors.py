"""Exception hierarchy. ToolError messages are fed back to the model so it can recover."""


class FluteError(Exception):
    """Base class for all expected, user-presentable errors."""


class ConfigError(FluteError):
    pass


class LLMError(FluteError):
    pass


class ToolError(FluteError):
    """Raised by tools. The message is fed back to the model so it can recover."""


class BudgetExceeded(FluteError):
    """The run used up its time or model-call budget."""


class ToolUnavailable(ToolError):
    """The tool cannot work right now (bad credentials, unreachable server). Retrying in the
    same run will not help, so the agent treats it as final."""


class SecurityError(ToolError):
    """A guardrail blocked an action. Also fed back to the model."""
