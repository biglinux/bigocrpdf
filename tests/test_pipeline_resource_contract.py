"""The pipeline must run within the budget it computed for the machine.

``compute_pipeline_config`` decides how many workers to start, how many pages
to hold in memory at once, and whether to collect garbage per page. Those
decisions are what keep the process inside a 2 GB container, so these tests
check that the pipeline applies them: a change that ignored the tier would
otherwise look identical to one that honoured it, until a small machine died
on a large PDF.

The OCR engine and the page workers are stubbed: the question here is which
configuration the pipeline commits to, not what the OCR returns.
"""

import gc
import os
import select
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bigocrpdf.services.ocr import page_worker
from bigocrpdf.services.ocr.config import ProcessingStats
from bigocrpdf.services.ocr.pipeline_chunked_ocr import ChunkedOCRMixin
from bigocrpdf.services.ocr.resource_manager import (
    ResourceProfile,
    ResourceTier,
    compute_pipeline_config,
)

A4 = [0, 0, 595, 842]

_POOL_PARENT = """
import logging, multiprocessing, os, time
from concurrent.futures import ProcessPoolExecutor
from bigocrpdf.services.ocr.page_worker import worker_init
pool = ProcessPoolExecutor(
    max_workers=1,
    mp_context=multiprocessing.get_context("forkserver"),
    initializer=worker_init,
    initargs=(logging.WARNING, os.getpid()),
)
print(pool.submit(os.getpid).result(), flush=True)
time.sleep(60)
"""


def _mixin() -> ChunkedOCRMixin:
    mixin = ChunkedOCRMixin()
    mixin.config = SimpleNamespace()
    mixin._start_ocr_worker = MagicMock(return_value=MagicMock(threads=4))
    mixin._raise_if_cancelled = MagicMock()
    return mixin


def _run(mixin: ChunkedOCRMixin, tmp_path: Path, pipe_cfg, profile, pages: int):
    executor = MagicMock()
    executor.__enter__.return_value = executor
    ctx = {
        "total_pages": pages,
        # Every page is excluded: the pipeline still sets up its executor,
        # chunking and OCR worker, which is all this file asserts on.
        "page_rotations": [
            SimpleNamespace(page_number=n, deleted=True, included_for_ocr=False)
            for n in range(1, pages + 1)
        ],
        "all_rotation_dicts": [{"mediabox": A4} for _ in range(pages)],
        "native_text_pages": set(),
        "page_encodings": {},
    }

    with (
        patch(
            "bigocrpdf.services.ocr.pipeline_chunked_ocr.ProcessPoolExecutor", return_value=executor
        ) as pool,
        patch(
            "bigocrpdf.services.ocr.pipeline_chunked_ocr.record_ocr_runtime_diagnostics"
        ) as diagnostics,
        patch("reportlab.pdfgen.canvas.Canvas", return_value=MagicMock()),
        patch.object(gc, "collect") as collect,
    ):
        mixin._run_chunked_ocr_pipeline(
            tmp_path / "input.pdf",
            tmp_path / "text.pdf",
            tmp_path / "images",
            tmp_path / "scratch",
            ctx,
            pipe_cfg,
            profile,
            ProcessingStats(),
            None,
        )
    return SimpleNamespace(pool=pool, collect=collect, diagnostics=diagnostics)


def _profile(available_mb: int, tier: ResourceTier, cpu_count: int = 8) -> ResourceProfile:
    return ResourceProfile(
        available_ram_mb=available_mb,
        total_ram_mb=max(available_mb, 2048),
        cpu_count=cpu_count,
        tier=tier,
    )


class TestConstrainedTier:
    """A small machine must be serialised, chunked small, and swept per page."""

    @pytest.fixture
    def outcome(self, tmp_path: Path):
        profile = _profile(1500, ResourceTier.CONSTRAINED)
        return _run(_mixin(), tmp_path, compute_pipeline_config(profile), profile, pages=12)

    def test_only_one_preprocessing_worker_starts(self, outcome):
        assert outcome.pool.call_args.kwargs["max_workers"] == 1

    def test_the_single_worker_is_recycled_after_each_page(self, outcome):
        """Otherwise one leaky page keeps its memory for the whole document."""
        assert outcome.pool.call_args.kwargs["max_tasks_per_child"] == 1

    def test_the_worker_initialiser_is_the_real_one(self, outcome):
        assert outcome.pool.call_args.kwargs["initializer"] is page_worker.worker_init

    def test_workers_do_not_fork_the_gui_process(self, outcome):
        assert outcome.pool.call_args.kwargs["mp_context"].get_start_method() == "forkserver"

    def test_workers_log_at_the_parent_level(self):
        import logging
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("forkserver"),
            initializer=page_worker.worker_init,
            initargs=(logging.DEBUG, os.getpid()),
        ) as pool:
            assert pool.submit(logging.getLogger().getEffectiveLevel).result() == logging.DEBUG

    def test_workers_exit_with_killed_parent(self):
        """A parent killed without cleanup must not leave its workers idle forever."""
        parent = subprocess.Popen(
            [sys.executable, "-c", _POOL_PARENT],
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        )
        try:
            started, _, _ = select.select([parent.stdout], [], [], 60)
            assert started, "the pool parent named no worker within 60 s"
            worker_pid = int(parent.stdout.readline())
            worker = os.pidfd_open(worker_pid)
            try:
                parent.kill()
                parent.wait(timeout=10)
                exited, _, _ = select.select([worker], [], [], 10)
                if not exited:
                    signal.pidfd_send_signal(worker, signal.SIGKILL)
                assert exited, f"pool worker {worker_pid} outlived its killed parent"
            finally:
                os.close(worker)
        finally:
            parent.kill()
            parent.wait(timeout=10)
            parent.stdout.close()

    def test_garbage_is_collected_after_every_page(self, tmp_path: Path):
        """gc_after_page is the tier's main lever against peak memory.

        Asserted on ``_flush_chunk_results``, which is where the flag is read;
        the per-chunk collect above it runs on every tier and so says nothing
        about this one.
        """
        mixin = _mixin()
        mixin._flush_chunk_page = MagicMock(return_value=0.0)
        pipe_cfg = compute_pipeline_config(_profile(1500, ResourceTier.CONSTRAINED))
        assert pipe_cfg.gc_after_page is True

        work_items = [{"page_num": n} for n in (1, 2, 3)]
        ocr_done = {index: ({}, item) for index, item in enumerate(work_items)}

        with patch.object(gc, "collect") as collect:
            mixin._flush_chunk_results(
                MagicMock(),
                ocr_done,
                work_items,
                [],
                ProcessingStats(),
                [],
                {},
                pipe_cfg,
            )

        assert collect.call_count == len(work_items)

    def test_no_per_page_collection_on_a_large_machine(self):
        """The sweep costs time; only the constrained tier pays for it."""
        mixin = _mixin()
        mixin._flush_chunk_page = MagicMock(return_value=0.0)
        pipe_cfg = compute_pipeline_config(_profile(64000, ResourceTier.ABUNDANT, cpu_count=32))
        assert pipe_cfg.gc_after_page is False

        work_items = [{"page_num": n} for n in (1, 2, 3)]
        ocr_done = {index: ({}, item) for index, item in enumerate(work_items)}

        with patch.object(gc, "collect") as collect:
            mixin._flush_chunk_results(
                MagicMock(), ocr_done, work_items, [], ProcessingStats(), [], {}, pipe_cfg
            )

        assert collect.call_count == 0

    def test_the_probmap_is_downscaled(self, tmp_path: Path):
        """A smaller DBNet input is the other lever on peak memory."""
        config = compute_pipeline_config(_profile(1500, ResourceTier.CONSTRAINED))

        assert config.downscale_probmap == 1024

    def test_exactly_one_ocr_subprocess_serves_the_run(self, tmp_path: Path):
        """Model loading dominates start-up, so it must not repeat per chunk."""
        mixin = _mixin()
        profile = _profile(1500, ResourceTier.CONSTRAINED)
        _run(mixin, tmp_path, compute_pipeline_config(profile), profile, pages=12)

        assert mixin._start_ocr_worker.call_count == 1
        assert mixin._start_ocr_worker.return_value.close.call_count == 1


class TestAbundantTier:
    @pytest.fixture
    def outcome(self, tmp_path: Path):
        profile = _profile(64000, ResourceTier.ABUNDANT, cpu_count=32)
        return _run(_mixin(), tmp_path, compute_pipeline_config(profile), profile, pages=40)

    def test_workers_are_capped(self, outcome):
        """The single OCR subprocess, not preprocessing, is the limit."""
        assert outcome.pool.call_args.kwargs["max_workers"] == 2

    def test_workers_are_not_recycled(self, outcome):
        """Recycling costs an interpreter start per page; only the small tier pays it."""
        assert outcome.pool.call_args.kwargs["max_tasks_per_child"] is None


class TestDiagnosticsReportTheEffectiveConfiguration:
    def test_the_worker_count_is_reported_not_assumed(self, tmp_path: Path):
        """``ocr_workers`` was hard-coded to 1, so every record misreported it."""
        profile = _profile(64000, ResourceTier.ABUNDANT, cpu_count=32)
        pipe_cfg = compute_pipeline_config(profile)

        outcome = _run(_mixin(), tmp_path, pipe_cfg, profile, pages=8)

        assert outcome.diagnostics.call_args.kwargs["ocr_workers"] == pipe_cfg.max_workers

    def test_the_tier_and_budget_are_recorded(self, tmp_path: Path):
        """A slow run on a small machine must be distinguishable from a slow one."""
        profile = _profile(1500, ResourceTier.CONSTRAINED)

        outcome = _run(_mixin(), tmp_path, compute_pipeline_config(profile), profile, pages=8)

        resource = outcome.diagnostics.call_args.kwargs["resource"]
        assert resource["tier"] == "CONSTRAINED"
        assert resource["available_ram_mb"] == 1500
        assert resource["gc_after_page"] is True
