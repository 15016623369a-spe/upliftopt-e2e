"""V3 异常与退出码：0 成功，2 配置错，3 缺依赖，4 验收失败，5 等待判断。"""
from __future__ import annotations

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_DEPENDENCY = 3
EXIT_ACCEPTANCE = 4
EXIT_WAIT = 5


class V3Error(Exception):
    exit_code = EXIT_ACCEPTANCE


class ConfigError(V3Error):
    """配置、参数或运行身份不合法。"""
    exit_code = EXIT_CONFIG


class DependencyError(V3Error):
    """缺少软件包、数据根、上游阶段或阶段实现。"""
    exit_code = EXIT_DEPENDENCY


class AcceptanceError(V3Error):
    """验收失败、证据损坏、上游哈希变化。"""
    exit_code = EXIT_ACCEPTANCE


class AccessDenied(AcceptanceError):
    """未授权读取标签或真值。"""


class LockHeld(AcceptanceError):
    """运行锁被占用或无法确认已失效。"""


class WaitUser(V3Error):
    """需要项目负责人判断（H1–H4）。"""
    exit_code = EXIT_WAIT
