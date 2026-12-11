"""GuideLLM benchmark provider for trace replay workloads (GuideLLM >= 0.7.1)."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from ._prewarm_dataset import prewarm_dataset_path
from .config import BenchmarkConfig
from .profiles import (
    ReplayProfile,
    prewarm_synthetic_data_config,
    profile_from_dict,
    render_prewarm_args,
    render_replay_data_cli,
    resolve_prewarm_token_stats,
)
from .providers import GuideLLMBenchmark


class GuideLLMTraceReplayBenchmark(GuideLLMBenchmark):
    """Benchmark provider that replays trace files via GuideLLM ``kind=replay``."""

    def start_benchmark(
        self, model_url: str, config: BenchmarkConfig
    ) -> subprocess.Popen:
        """Start trace replay benchmark, optionally after a concurrent prewarm run."""
        self._logger.info(
            f"Starting GuideLLM trace replay benchmark for {config.model}"
        )

        self._validate_runtime(model_url, config)

        self._results_file = self._get_results_file_path()

        if config.prewarm is not None:
            self._run_prewarm(model_url, config)

        cmd = self._build_guidellm_command(model_url, config, self._results_file)

        self._logger.info(f"Running: {' '.join(cmd)}")
        self._logger.info(f"Results will be saved to: {self._results_file}")

        return self._launch_subprocess(cmd, config)

    def _build_guidellm_command(
        self, model_url: str, config: BenchmarkConfig, results_file: str
    ) -> list[str]:
        profile = profile_from_dict(config.profile)
        if not isinstance(profile, ReplayProfile):
            raise ValueError(
                "benchmark_type 'guidellm_trace_replay' requires profile.kind='replay'"
            )

        cmd = self._build_guidellm_base_command(model_url, config, results_file)
        cmd.extend(render_replay_data_cli(config, profile))
        return cmd

    @staticmethod
    def _prewarm_tokenizer(config: BenchmarkConfig) -> dict[str, Any]:
        processor = config.processor if config.processor is not None else config.model
        return {
            "kind": "huggingface_auto",
            "model": processor,
            "load_kwargs": {"trust_remote_code": True},
        }

    def _build_prewarm_command(
        self,
        model_url: str,
        config: BenchmarkConfig,
        profile: ReplayProfile,
        prewarm_results_file: str,
        *,
        data: dict[str, Any] | None = None,
    ) -> list[str]:
        """Build a short concurrent GuideLLM run to warm up vLLM kernels."""
        if data is None:
            stats = resolve_prewarm_token_stats(config, profile, self._logger)
            data = prewarm_synthetic_data_config(stats)

        cmd = [
            "guidellm",
            "run",
            "--backend",
            f"kind=openai_http,target={model_url},model={config.model}",
            "--tokenizer",
            json.dumps(self._prewarm_tokenizer(config)),
        ]
        cmd.extend(
            render_prewarm_args(config, config.prewarm, data, prewarm_results_file)
        )
        return cmd

    def _cached_prewarm_data(
        self,
        config: BenchmarkConfig,
        profile: ReplayProfile,
        prewarm_results_file: str,
        timeout: float,
    ) -> dict[str, Any] | None:
        if self._trial_context is None or not (
            isinstance(config.samples, int) and config.samples > 0
        ):
            return None

        stats = resolve_prewarm_token_stats(config, profile, self._logger)
        data = prewarm_synthetic_data_config(stats)
        tokenizer = self._prewarm_tokenizer(config)
        results_path = Path(prewarm_results_file)
        path = prewarm_dataset_path(
            results_path.parent / "prewarm_datasets",
            self._trial_context["study_name"],
            tokenizer,
            data,
            config.samples,
        )
        if not path.is_file():
            self._logger.info(f"Preparing {config.samples} synthetic prewarm requests")
            cmd = [
                sys.executable,
                "-m",
                "auto_tune_vllm.benchmarks._prewarm_dataset",
                str(path),
                json.dumps(tokenizer),
                json.dumps(data),
                str(config.samples),
            ]
            self._run_prewarm_subprocess(
                cmd,
                config,
                str(results_path.with_suffix(".preparation.log")),
                timeout,
                "Prewarm dataset preparation",
            )
        self._logger.info(f"Using prewarm dataset {path}")
        return {
            "kind": "json_file",
            "path": str(path),
            "load_kwargs": {"split": "train"},
        }

    def _prewarm_results_path(self) -> str:
        results_path = Path(self._results_file)
        if results_path.name.endswith("_benchmark_results.json"):
            return str(
                results_path.with_name(
                    results_path.name.replace(
                        "_benchmark_results.json", "_prewarm_results.json"
                    )
                )
            )
        return str(
            results_path.with_name(f"{results_path.stem}_prewarm{results_path.suffix}")
        )

    def _run_prewarm(self, model_url: str, config: BenchmarkConfig) -> None:
        profile = profile_from_dict(config.profile)
        if not isinstance(profile, ReplayProfile):
            raise ValueError(
                "benchmark_type 'guidellm_trace_replay' requires profile.kind='replay'"
            )

        prewarm_results_file = self._prewarm_results_path()
        prewarm_log_path = str(Path(prewarm_results_file).with_suffix(".prewarm.log"))
        duration = float(config.prewarm["duration"])
        timeout = max(duration * 2, duration + 30)
        data = self._cached_prewarm_data(config, profile, prewarm_results_file, timeout)
        cmd = self._build_prewarm_command(
            model_url, config, profile, prewarm_results_file, data=data
        )
        self._logger.info(
            f"Running prewarm ({duration:.0f}s, "
            f"concurrency={config.prewarm['concurrency']}): {' '.join(cmd)}"
        )

        self._run_prewarm_subprocess(cmd, config, prewarm_log_path, timeout, "Prewarm")

    def _run_prewarm_subprocess(
        self,
        cmd: list[str],
        config: BenchmarkConfig,
        log_path: str,
        timeout: float,
        description: str,
    ) -> None:
        process = self._launch_subprocess(cmd, config, log_path=log_path)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._logger.error(
                f"{description} did not finish within {timeout:.0f}s; terminating subprocess"
            )
            self.terminate_benchmark()
            self._clear_process_handles()
            raise RuntimeError(
                f"{description} did not finish within {timeout:.0f}s; trial aborted"
            )

        self._clear_process_handles()

        if returncode == 0:
            self._logger.info(f"{description} completed successfully")
            return

        if returncode < 0 and -returncode in (signal.SIGTERM, signal.SIGKILL):
            raise KeyboardInterrupt(f"{description} cancelled")

        log_tail = self.get_last_log_lines()
        raise RuntimeError(
            f"{description} failed with exit code {returncode}; trial aborted. "
            f"Log tail:\n{log_tail}"
        )

    def _clear_process_handles(self) -> None:
        self._process = None
        self._process_pid = None
        self._process_pgid = None
