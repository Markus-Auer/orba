from __future__ import annotations

import subprocess
import sys

from orba.application.sam_startup import LocalSamStopOutcome, LocalSamStopResult


def stop_owned_process(
    process: subprocess.Popen[bytes], *, graceful_timeout_seconds: float = 5.0,
    force_timeout_seconds: float = 1.0, platform_name: str | None = None,
) -> LocalSamStopResult:
    """Stop only the retained child capability, with bounded waits and retryable failure."""
    if process.poll() is not None:
        return LocalSamStopResult(LocalSamStopOutcome.ALREADY_EXITED, "The SAM server had already exited.")
    try:
        process.terminate()
        process.wait(timeout=graceful_timeout_seconds)
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is not None:
            return LocalSamStopResult(LocalSamStopOutcome.ALREADY_EXITED, "The SAM server exited before termination completed.")
        try:
            process.kill()
            process.wait(timeout=force_timeout_seconds)
        except (OSError, subprocess.TimeoutExpired) as error:
            if process.poll() is not None:
                return LocalSamStopResult(LocalSamStopOutcome.ALREADY_EXITED, "The SAM server exited during forced termination.")
            return LocalSamStopResult(LocalSamStopOutcome.FAILED, f"{type(error).__name__}: {error}")
        return LocalSamStopResult(LocalSamStopOutcome.FORCED, "The SAM server required forced termination.")
    if (platform_name or sys.platform) == "win32":
        return LocalSamStopResult(LocalSamStopOutcome.FORCED, "The SAM server was terminated through Windows process control.")
    return LocalSamStopResult(LocalSamStopOutcome.GRACEFUL, "The SAM server exited after graceful termination.")
