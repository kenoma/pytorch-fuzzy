from __future__ import annotations
from typing import Optional, Sequence
import torch
from torch import nn, Tensor


class FuzzyLayerBase(nn.Module):
    """
    Базовый слой нечёткой логики с разложением Холецкого:

        A       — нижнетреугольная матрица (фактор Холецкого):
                    diag(A)           = scales   (> 0)
                    strict_lower(A)   = rot
                    strict_upper(A)   = 0
        M       = Aᵀ A                — симметричная положительно определенная матрица
        y_j     = A_j (x - c_j)       (с учётом input_mask)
        rx2_j   = ‖ y_j ‖²            = (x-c)ᵀ M (x-c)  — Махаланобис²
        mu_j(x) = _membership(rx2_j)  (определяется в подклассе)
        out_j   = mu_j * active_mask_j
        
        Примечание: scales - при построени М берется по модулю |scales| + eps
    """

    def __init__(
        self,
        initial_centers: Tensor,            # (size_out, size_in)
        initial_scales: Tensor,             # (size_out, size_in), диагональ L
        trainable: bool = True,
        input_mask: Optional[Tensor] = None,
        active_mask: Optional[Tensor] = None,
    ):
        super().__init__()
        if initial_centers.shape != initial_scales.shape:
            raise ValueError(
                f"centers {tuple(initial_centers.shape)} != "
                f"scales {tuple(initial_scales.shape)}"
            )
        self.size_out, self.size_in = initial_centers.shape

        self.centers = nn.Parameter(initial_centers.float(), requires_grad=trainable)
        # `scales` — диагональ фактора Холецкого A, хранятся «как есть».
        # Для математической корректности (SPD метрики M = Aᵀ A)
        # должны оставаться положительными в ходе обучения.
        self.scales  = nn.Parameter(initial_scales.float(),  requires_grad=trainable)

        n = self.size_in
        n_off = n * (n - 1) // 2
        # `rot` — элементы СТРОГО НИЖНЕГО треугольника фактора Холецкого.
        self.rot = nn.Parameter(
            torch.zeros(self.size_out, n_off), requires_grad=trainable
        )

        iu = torch.triu_indices(n, n, offset=1)
        self.register_buffer("_il_row", iu[0], persistent=False)
        self.register_buffer("_il_col", iu[1], persistent=False)

        if active_mask is None:
            am = torch.ones(self.size_out)
        else:
            am = torch.as_tensor(active_mask).float().view(-1)
            if am.shape != (self.size_out,):
                raise ValueError(
                    f"active_mask shape must be ({self.size_out},), "
                    f"got {tuple(am.shape)}"
                )
        self.register_buffer("active_mask", am)

        if input_mask is None:
            self.register_buffer("input_mask", None, persistent=False)
        else:
            im = torch.as_tensor(input_mask).float()
            if im.shape != (self.size_out, self.size_in):
                raise ValueError(
                    f"input_mask shape must be ({self.size_out}, {self.size_in}), "
                    f"got {tuple(im.shape)}"
                )
            self.register_buffer("input_mask", im)

    def _build_A(self, eps = 1e-7) -> Tensor:
        """
        Нижнетреугольный фактор Холецкого A, shape (size_out, n, n):
            diag(A)         = scales
            strict_lower(A) = rot
            strict_upper(A) = 0
        Метрика M = Aᵀ A положительно определена при scales > 0, scales -> |scales| + eps.
        """
        A = torch.diag_embed(self.scales.abs() + eps)
        A = A.clone()
        if self.size_in > 1:
            A[:, self._il_col, self._il_row] = self.rot
        return A

    def _build_metric(self) -> Tensor:
        """Симметричная SPD-матрица M = Aᵀ A (Холецкий)."""
        A = self._build_A()
        return A.transpose(-1, -2) @ A

    def _rx2(self, x: Tensor) -> Tensor:
        A    = self._build_A()                                  # (out, n, n)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)       # (batch, out, n)
        if self.input_mask is not None:
            diff = diff * self.input_mask.unsqueeze(0)
        if self._rx2_lean(diff):
            # y_j = A_j d_j через bmm, где батчем идут термы: без раскрытия A
            # в (batch, out, n, n). Нужно при больших d_fuzzy (512 терм x
            # batch 1024 = 537 MiB на один forward, и это держит autograd).
            d = diff.transpose(0, 1)                            # (out, batch, n)
            mul = torch.bmm(d, A.transpose(-1, -2)).transpose(0, 1)
        else:
            mul = torch.matmul(A.unsqueeze(0),
                               diff.unsqueeze(-1)).squeeze(-1)
        return (mul * mul).sum(dim=-1)                          # (batch, out)

    @staticmethod
    def _rx2_lean(diff: Tensor, budget = 1.0e8) -> bool:
        """Щадящий путь — для слоёв с большим числом терм.

        По наивному пути A раскрывается в (batch, out, n, n): при d_fuzzy=512
        это 537 MB на один forward с batch=1024 (и их держит autograd), при
        64 термах — 67 MB, что нормально. Условие по `out` гарантирует, что
        прежние конфигурации (d_fuzzy=64) считаются наивным путём побитово
        как раньше.
        """
        batch, out, n = diff.shape
        return out >= 128 and batch * out * n * n * diff.element_size() > budget

    def forward(self, x: Tensor) -> Tensor:
        out = self._membership(self._rx2(x))                    # (batch, out)
        if not torch.all(self.active_mask == 1):
            out = out * self.active_mask
        return out

    def _membership(self, rx2: Tensor) -> Tensor:               # override me
        raise NotImplementedError

    @property
    def n_active(self) -> int:
        return int(self.active_mask.sum().item())

    @property
    def active_indices(self) -> Tensor:
        return torch.nonzero(self.active_mask, as_tuple=False).view(-1)

    def set_active(self, indices: Sequence[int], active: bool = True) -> None:
        idx = torch.as_tensor(list(indices), dtype=torch.long,
                              device=self.active_mask.device)
        self.active_mask[idx] = float(bool(active))

    def reset_mask(self) -> None:
        self.active_mask.fill_(1.0)

    @torch.no_grad()
    def prune_inactive(self) -> "FuzzyLayerBase":
        keep = self.active_mask.bool()
        if keep.all():
            return self
        kept_idx = torch.nonzero(keep, as_tuple=False).view(-1)

        self._replace_param("centers", self.centers.data[kept_idx])
        self._replace_param("scales",  self.scales.data[kept_idx])
        self._replace_param("rot",     self.rot.data[kept_idx])

        self._prune_extra(kept_idx)

        self.active_mask = self.active_mask[kept_idx].contiguous()
        if self.input_mask is not None:
            self.input_mask = self.input_mask[kept_idx].contiguous()

        self.size_out = int(keep.sum().item())
        return self

    def _prune_extra(self, kept_idx: Tensor) -> None:
        pass

    def _replace_param(self, name: str, data: Tensor) -> None:
        old: nn.Parameter = getattr(self, name)
        new = nn.Parameter(data.clone(), requires_grad=old.requires_grad)
        delattr(self, name)
        self.register_parameter(name, new)

    def get_centroids(self) -> Tensor:
        return self.centers.detach().clone()

    def get_transformation_matrix(self) -> Tensor:
        """Фактор Холецкого A (нижнетреугольный)."""
        return self._build_A()

    def get_metric_matrix(self) -> Tensor:
        """SPD-метрика M = Aᵀ A."""
        return self._build_metric()

    def get_transformation_matrix_eigenvals(self) -> Tensor:
        """
        Собственные значения SPD-метрики M = Aᵀ A.
        Все строго положительны при scales > 0 (то и есть условие
        валидности разложения Холецкого).
        """
        return torch.linalg.eigvalsh(self._build_metric())

    def freeze(self, centers=False, scales=False, rot=False) -> "FuzzyLayerBase":
        if centers: self.centers.requires_grad_(False)
        if scales:  self.scales.requires_grad_(False)
        if rot:     self.rot.requires_grad_(False)
        return self

    def set_requires_grad_centroids(self, flag: bool): self.centers.requires_grad_(flag)
    def set_requires_grad_scales(self,    flag: bool): self.scales.requires_grad_(flag)
    def set_requires_grad_rot(self,       flag: bool): self.rot.requires_grad_(flag)

    @classmethod
    def from_dimensions(cls, size_in: int, size_out: int, trainable: bool = True, **kw):
        return cls(
            torch.randn(size_out, size_in),
            torch.ones(size_out, size_in),
            trainable=trainable,
            **kw,
        )

    @classmethod
    def from_centers(cls, centers, scales=None, trainable: bool = True, **kw):
        centers = torch.as_tensor(centers, dtype=torch.float32)
        scales  = (torch.ones_like(centers) if scales is None
                   else torch.as_tensor(scales, dtype=torch.float32))
        return cls(centers, scales, trainable=trainable, **kw)

    from_centers_and_scales = from_centers