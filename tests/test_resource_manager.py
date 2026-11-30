"""Tests for resource_manager module."""

from unittest.mock import MagicMock, patch

import pytest

from bigocrpdf.services.ocr.config import OCRConfig
from bigocrpdf.services.ocr.resource_manager import (
    PipelineConfig,
    ResourceProfile,
    ResourceTier,
    compute_pipeline_config,
    detect_resources,
    enforce_pdf_resource_limits,
    estimate_page_megapixels,
    select_pdf_page_render_dpi,
    select_render_dpi_for_page,
)


class TestResourceTier:
    def test_enum_members(self):
        assert ResourceTier.CONSTRAINED.name == "CONSTRAINED"
        assert ResourceTier.MODERATE.name == "MODERATE"
        assert ResourceTier.ABUNDANT.name == "ABUNDANT"


class TestResourceProfile:
    def test_frozen(self):
        p = ResourceProfile(
            available_ram_mb=4096, total_ram_mb=16384, cpu_count=8, tier=ResourceTier.MODERATE
        )
        assert p.available_ram_mb == 4096
        assert p.total_ram_mb == 16384
        assert p.cpu_count == 8
        assert p.tier == ResourceTier.MODERATE

    def test_immutable(self):
        p = ResourceProfile(
            available_ram_mb=4096, total_ram_mb=16384, cpu_count=8, tier=ResourceTier.MODERATE
        )
        with pytest.raises(AttributeError):
            p.available_ram_mb = 0  # pyright: ignore[reportAttributeAccessIssue]


class TestDetectResources:
    def test_with_psutil(self):
        mock_mem = MagicMock()
        mock_mem.available = 4 * 1024 * 1024 * 1024  # 4 GB
        mock_mem.total = 16 * 1024 * 1024 * 1024  # 16 GB

        mock_psutil = MagicMock()
        mock_psutil.virtual_memory.return_value = mock_mem

        with (
            patch.dict("sys.modules", {"psutil": mock_psutil}),
            patch("builtins.open", side_effect=OSError),
            patch("os.sched_getaffinity", return_value=set(range(8))),
        ):
            profile = detect_resources()

        assert profile.available_ram_mb == 4096
        assert profile.total_ram_mb == 16384
        assert profile.cpu_count == 8
        assert profile.tier == ResourceTier.MODERATE

    def test_tier_constrained(self):
        mock_mem = MagicMock()
        mock_mem.available = 1 * 1024 * 1024 * 1024  # 1 GB
        mock_mem.total = 4 * 1024 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.virtual_memory.return_value = mock_mem

        with (
            patch.dict("sys.modules", {"psutil": mock_psutil}),
            patch("builtins.open", side_effect=OSError),
            patch("os.sched_getaffinity", return_value=set(range(4))),
        ):
            profile = detect_resources()

        assert profile.tier == ResourceTier.CONSTRAINED

    def test_tier_abundant(self):
        mock_mem = MagicMock()
        mock_mem.available = 12 * 1024 * 1024 * 1024  # 12 GB
        mock_mem.total = 32 * 1024 * 1024 * 1024

        mock_psutil = MagicMock()
        mock_psutil.virtual_memory.return_value = mock_mem

        with (
            patch.dict("sys.modules", {"psutil": mock_psutil}),
            patch("builtins.open", side_effect=OSError),
            patch("os.sched_getaffinity", return_value=set(range(16))),
        ):
            profile = detect_resources()

        assert profile.tier == ResourceTier.ABUNDANT

    def test_fallback_without_psutil(self):
        meminfo = (
            "MemTotal:       16384000 kB\n"
            "MemFree:         2000000 kB\n"
            "MemAvailable:    5000000 kB\n"
            "Buffers:          500000 kB\n"
            "Cached:          2000000 kB\n"
        )
        # Force psutil import to fail
        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "psutil":
                raise ImportError("no psutil")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            meminfo_cm = MagicMock()
            meminfo_cm.__enter__ = lambda s: iter(meminfo.splitlines(True))
            meminfo_cm.__exit__ = MagicMock(return_value=False)

            def _open_side_effect(path, *a, **kw):
                if "/proc/meminfo" in str(path):
                    return meminfo_cm
                raise OSError("not available")

            with (
                patch("builtins.open", side_effect=_open_side_effect),
                patch("os.sched_getaffinity", return_value=set(range(4))),
            ):
                profile = detect_resources()
                assert profile.available_ram_mb == 5000000 // 1024
                assert profile.total_ram_mb == 16384000 // 1024
                assert profile.cpu_count == 4


class TestComputePipelineConfig:
    def _profile(self, ram_mb, cpu, tier):
        return ResourceProfile(
            available_ram_mb=ram_mb, total_ram_mb=ram_mb * 2, cpu_count=cpu, tier=tier
        )

    def test_constrained_single_worker(self):
        p = self._profile(1500, 4, ResourceTier.CONSTRAINED)
        cfg = compute_pipeline_config(p)
        assert cfg.max_workers == 1
        assert cfg.chunk_size == 4
        assert cfg.gc_after_page is True
        assert cfg.downscale_probmap == 1024

    def test_moderate_balanced(self):
        p = self._profile(4096, 8, ResourceTier.MODERATE)
        cfg = compute_pipeline_config(p)
        assert 1 <= cfg.max_workers <= 6
        assert cfg.chunk_size == 8
        assert cfg.gc_after_page is False
        assert cfg.downscale_probmap == 1536

    def test_abundant_high_performance(self):
        p = self._profile(16384, 16, ResourceTier.ABUNDANT)
        cfg = compute_pipeline_config(p)
        assert cfg.max_workers > 1
        assert cfg.max_workers <= 12
        assert cfg.gc_after_page is False
        assert cfg.downscale_probmap == 1536

    def test_abundant_respects_cpu_cap(self):
        p = self._profile(65536, 4, ResourceTier.ABUNDANT)  # Huge RAM, few CPUs
        cfg = compute_pipeline_config(p)
        assert cfg.max_workers <= 4  # capped by cpu - 2

    def test_moderate_respects_ram_cap(self):
        p = self._profile(700, 16, ResourceTier.MODERATE)  # Low RAM, many CPUs
        cfg = compute_pipeline_config(p)
        assert cfg.max_workers >= 1

    def test_returns_pipeline_config_type(self):
        p = self._profile(8192, 8, ResourceTier.ABUNDANT)
        cfg = compute_pipeline_config(p)
        assert isinstance(cfg, PipelineConfig)

    def test_ocr_threads_always_at_least_2(self):
        for tier in ResourceTier:
            p = self._profile(2000, 2, tier)
            cfg = compute_pipeline_config(p)
            assert cfg.ocr_threads >= 2


class TestPdfResourceLimits:
    def test_estimates_page_megapixels_from_points_and_dpi(self):
        megapixels = estimate_page_megapixels(612, 792, 300)
        assert 8.0 < megapixels < 9.0

    def test_accepts_pdf_within_limits(self):
        config = OCRConfig(max_pdf_pages=10)
        enforce_pdf_resource_limits(2, config)

    def test_page_count_limit_is_disabled_by_default(self):
        config = OCRConfig(max_pdf_pages=0)
        enforce_pdf_resource_limits(10_000, config)

    def test_rejects_too_many_pages(self):
        config = OCRConfig(max_pdf_pages=1)
        with pytest.raises(ValueError, match="configured limit is 1"):
            enforce_pdf_resource_limits(2, config)

    def test_render_dpi_stays_preferred_when_within_budget(self):
        assert select_render_dpi_for_page(612, 792, 300, 45) == 300

    def test_render_dpi_is_reduced_to_megapixel_budget(self):
        dpi = select_render_dpi_for_page(612, 792, 300, 1)
        assert 90 <= dpi <= 110

    def test_render_dpi_downscales_photo_sized_page_box(self):
        """A photo PDF placing one point per source pixel must still render."""
        assert select_render_dpi_for_page(3864, 2814, 300, 45) == 146

    def test_render_dpi_fits_metres_wide_page(self):
        # A phone photo wrapped at 96 dpi: 15360x19968 pixels, 160x208 inches.
        dpi = select_render_dpi_for_page(160 * 72, 208 * 72, 300, 45)
        assert dpi == 36
        assert estimate_page_megapixels(160 * 72, 208 * 72, dpi) <= 45

    def test_render_dpi_rejects_huge_page(self):
        with pytest.raises(ValueError, match="even at 1 DPI"):
            select_render_dpi_for_page(10_000 * 72, 10_000 * 72, 300, 45)

    def test_render_dpi_rejects_invalid_page_dimensions(self):
        with pytest.raises(ValueError, match="invalid dimensions"):
            select_render_dpi_for_page(0, 792, 300, 45)

    def test_pdf_render_budget_accounts_for_user_unit(self, tmp_path):
        import pikepdf

        pdf_path = tmp_path / "large-user-unit.pdf"
        pdf = pikepdf.Pdf.new()
        page = pdf.add_blank_page(page_size=(612, 792))
        page["/UserUnit"] = 10
        pdf.save(pdf_path)

        # 85 x 110 inches: 93.5 MP at 100 DPI, so it renders lower.
        dpi = select_pdf_page_render_dpi(pdf_path, 1, 300, 45)
        assert dpi == 69
        assert estimate_page_megapixels(6120, 7920, dpi) <= 45

    def test_pdf_render_budget_rejects_invalid_page_number(self, tmp_path):
        with pytest.raises(ValueError, match="Invalid PDF page number"):
            select_pdf_page_render_dpi(tmp_path / "unused.pdf", 0, 300, 45)

    @pytest.mark.parametrize("user_unit", [0, -10])
    def test_pdf_render_budget_rejects_invalid_user_unit(self, tmp_path, user_unit):
        import pikepdf

        pdf_path = tmp_path / "bad-user-unit.pdf"
        with pikepdf.Pdf.new() as pdf:
            pdf.add_blank_page(page_size=(612, 792))["/UserUnit"] = user_unit
            pdf.save(pdf_path)

        with pytest.raises(ValueError, match="UserUnit"):
            select_pdf_page_render_dpi(pdf_path, 1, 300, 45)
