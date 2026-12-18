"""Fused selective-scan kernel in Triton (forward and backward), backend "kernel".

Needs a CUDA GPU and Triton; on any other machine calling it raises a clear RuntimeError and everything else
in the package is unaffected. The algorithm is mamba/ssm_lanes.py (CPU, tested in fp64); this file only maps it onto
a GPU. Validation so far: Kaggle T4 (sm_75), Triton 3.6.0, torch 2.11, cuda:0 and cuda:1 of one machine; see PROJECT_LOG.md.
Nothing is known about other GPUs or Triton versions.

Mapping. One program handles one batch element and BD channels; it holds their (BD, BN) state tile in registers and
steps through time. A_bar, B_bar and C h are formed inside the kernel, so nothing of size l*d*n is written to global
memory. Forward saves the state at each chunk start (b, l/K, d, n). Backward visits chunks last to first, recomputes the
chunk's states into a small per-program scratch (K, BD, BN) in global memory (Triton has no per-thread indexable array;
the scratch is b*d*K*BN*4 bytes in total, 4 MiB at b=2, d=512, n=16, K=64, and independent of l), then runs lam backwards.

Reductions. dx and ddelta are per lane. dB and dC sum over channels, which are split over programs: they use
atomic_add into fp32 buffers, so their last bits can change from run to run. Why not per-program partials for them too:
that needs b*l*ceil(d/BD)*n floats (about 0.5 GB at b=8, l=16384, d=1024, n=16), which is the l-sized traffic the
kernel exists to avoid. dA and dD sum over batch and time: each program writes its own partial (b, d, n) / (b, d)
and torch reduces over b afterwards, which is deterministic. Memory layout stays (b, l, d); a length-last layout and the
cost of transposes were not measured.
Inputs may be fp16; state, delta, A_bar and every accumulator are fp32.
"""
from __future__ import annotations

import os

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:  # laptop without Triton
    HAVE_TRITON = False

DEFAULT_CHUNK = 64


if HAVE_TRITON:
    @triton.jit
    def _expm1(z):
        # exp(z) - 1 cancels for small |z|; below 0.5 use the Taylor series (terms to z^10, error < 1e-10 relative)
        s = z * (1.0 + z * (0.5 + z * (1.0 / 6 + z * (1.0 / 24 + z * (1.0 / 120 + z * (1.0 / 720 + z * (
            1.0 / 5040 + z * (1.0 / 40320 + z * (1.0 / 362880 + z / 3628800)))))))))
        return tl.where(tl.abs(z) < 0.5, s, tl.exp(z) - 1.0)

    @triton.jit
    def _phi(z):
        # (z e^z - expm1(z)) / z^2; series below |z| = 0.2, same coefficients as mamba/ssm_scan.py through z^11 (that one goes to z^12)
        small = tl.abs(z) < 0.2
        zs = tl.where(small, 1.0, z)
        direct = (zs * tl.exp(zs) - _expm1(zs)) / (zs * zs)
        series = (0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (0.006944444444444444 + z * (
            0.0011904761904761906 + z * (0.00017361111111111112 + z * (2.2045855379188714e-05 + z * (
                2.48015873015873e-06 + z * (2.505210838544172e-07 + z * (2.296443268665491e-08 + z * 1.9270852604185937e-09)))))))))))
        return tl.where(small, series, direct)

    @triton.jit
    def _fwd_kernel(x_ptr, dl_ptr, A_ptr, B_ptr, C_ptr, D_ptr, h0_ptr, y_ptr, hl_ptr, bnd_ptr,
                    L, Dm, N, NCH,
                    HAS_H0: tl.constexpr, ZOH: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr):
        pb = tl.program_id(0)
        ds = tl.program_id(1) * BD + tl.arange(0, BD)
        ns = tl.arange(0, BN)
        dm, nm = ds < Dm, ns < N
        m2 = dm[:, None] & nm[None, :]
        tile = ds[:, None] * N + ns[None, :]
        A = tl.load(A_ptr + tile, mask=m2, other=-1.0)
        Dv = tl.load(D_ptr + ds, mask=dm, other=0.0)
        if HAS_H0:
            h = tl.load(h0_ptr + pb * Dm * N + tile, mask=m2, other=0.0)
        else:
            h = tl.zeros([BD, BN], dtype=tl.float32)
        for t in range(L):
            tl.store(bnd_ptr + (pb * NCH + t // K) * Dm * N + tile, h, mask=m2 & (t % K == 0))
            xt = tl.load(x_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
            dt = tl.load(dl_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
            Bt = tl.load(B_ptr + (pb * L + t) * N + ns, mask=nm, other=0.0).to(tl.float32)
            Ct = tl.load(C_ptr + (pb * L + t) * N + ns, mask=nm, other=0.0).to(tl.float32)
            z = dt[:, None] * A
            a = tl.exp(z)
            if ZOH:
                g = _expm1(z) / A
            else:
                g = dt[:, None]
            h = a * h + g * Bt[None, :] * xt[:, None]
            y = tl.sum(h * Ct[None, :], axis=1) + Dv * xt
            tl.store(y_ptr + (pb * L + t) * Dm + ds, y, mask=dm)
        tl.store(hl_ptr + pb * Dm * N + tile, h, mask=m2)

    @triton.jit
    def _bwd_kernel(x_ptr, dl_ptr, A_ptr, B_ptr, C_ptr, D_ptr, bnd_ptr, gy_ptr, gh_ptr, scr_ptr,
                    dx_ptr, ddl_ptr, dB_ptr, dC_ptr, dA_ptr, dD_ptr, dh0_ptr,
                    L, Dm, N, NCH, NPD,
                    ZOH: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr):
        pb = tl.program_id(0)
        pd = tl.program_id(1)
        ds = pd * BD + tl.arange(0, BD)
        ns = tl.arange(0, BN)
        dm, nm = ds < Dm, ns < N
        m2 = dm[:, None] & nm[None, :]
        tile = ds[:, None] * N + ns[None, :]
        full = tl.arange(0, BD)[:, None] * BN + tl.arange(0, BN)[None, :]      # offsets inside this program's scratch
        scr = scr_ptr + ((pb * NPD + pd) * K) * BD * BN
        A = tl.load(A_ptr + tile, mask=m2, other=-1.0)
        Dv = tl.load(D_ptr + ds, mask=dm, other=0.0)
        carry = tl.load(gh_ptr + pb * Dm * N + tile, mask=m2, other=0.0)         # a_{t+1} lam_{t+1}, or grad on h_last
        dA_acc = tl.zeros([BD, BN], dtype=tl.float32)
        dD_acc = tl.zeros([BD], dtype=tl.float32)
        for ci in range(NCH):
            c = NCH - 1 - ci
            t0 = c * K
            klen = tl.minimum(K, L - t0)
            h = tl.load(bnd_ptr + (pb * NCH + c) * Dm * N + tile, mask=m2, other=0.0)
            for k in range(klen):                                    # recompute: state before each step -> scratch
                tl.store(scr + k * BD * BN + full, h)
                t = t0 + k
                xt = tl.load(x_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
                dt = tl.load(dl_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
                Bt = tl.load(B_ptr + (pb * L + t) * N + ns, mask=nm, other=0.0).to(tl.float32)
                z = dt[:, None] * A
                a = tl.exp(z)
                if ZOH:
                    g = _expm1(z) / A
                else:
                    g = dt[:, None]
                h = a * h + g * Bt[None, :] * xt[:, None]
            tl.debug_barrier()                                       # scratch written by other threads is read next
            for kk in range(klen):
                k = klen - 1 - kk
                t = t0 + k
                h_prev = tl.load(scr + k * BD * BN + full)
                xt = tl.load(x_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
                dt = tl.load(dl_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
                gyt = tl.load(gy_ptr + (pb * L + t) * Dm + ds, mask=dm, other=0.0).to(tl.float32)
                Bt = tl.load(B_ptr + (pb * L + t) * N + ns, mask=nm, other=0.0).to(tl.float32)
                Ct = tl.load(C_ptr + (pb * L + t) * N + ns, mask=nm, other=0.0).to(tl.float32)
                z = dt[:, None] * A
                a = tl.exp(z)
                Bx = Bt[None, :] * xt[:, None]
                if ZOH:
                    g = _expm1(z) / A
                    gp = a
                    p = (dt * dt)[:, None] * _phi(z)
                else:
                    g = dt[:, None]
                    gp = 1.0
                    p = 0.0
                h_t = a * h_prev + g * Bx
                lam = gyt[:, None] * Ct[None, :] + carry
                tl.store(dx_ptr + (pb * L + t) * Dm + ds, tl.sum(lam * g * Bt[None, :], axis=1) + Dv * gyt, mask=dm)
                tl.store(ddl_ptr + (pb * L + t) * Dm + ds, tl.sum(lam * (A * a * h_prev + gp * Bx), axis=1), mask=dm)
                dA_acc += lam * (dt[:, None] * a * h_prev + p * Bx)
                dD_acc += gyt * xt
                tl.atomic_add(dB_ptr + (pb * L + t) * N + ns, tl.sum(lam * g * xt[:, None], axis=0), mask=nm)
                tl.atomic_add(dC_ptr + (pb * L + t) * N + ns, tl.sum(gyt[:, None] * h_t, axis=0), mask=nm)
                carry = a * lam
            tl.debug_barrier()                                       # next chunk overwrites the scratch
        tl.store(dA_ptr + pb * Dm * N + tile, dA_acc, mask=m2)
        tl.store(dD_ptr + pb * Dm + ds, dD_acc, mask=dm)
        tl.store(dh0_ptr + pb * Dm * N + tile, carry, mask=m2)


def _launch_params(n: int) -> tuple[int, int, int]:
    """(channels per program BD, padded state width BN, warps). If MAMBA_KERNEL_BD and MAMBA_KERNEL_WARPS16 are set (the Amendment 16 sweep),
    they replace the default (64, 4): BD channels per program, and WARPS16 warps at a 16-wide state, scaled with the state width (1 to 8)."""
    bn = max(2, 1 << (n - 1).bit_length())
    # Default BD=64, WARPS16=4: the Amendment 16 sweep on one T4 (job p, forward + backward, n=16): best geometric mean of the time ratios at the E1
    # and E5 shapes (21% and 11% faster than the old rule), and the full kernel test file passed with it (n from 1 to 256 use this same scaling). Before: BD=16 and 1 to 4 warps by BD x BN. Untuned for other GPUs.
    bd, w16 = (int(os.environ["MAMBA_KERNEL_BD"]), int(os.environ["MAMBA_KERNEL_WARPS16"])) if "MAMBA_KERNEL_BD" in os.environ else (64, 4)
    return bd, bn, min(8, max(1, w16 * bn // 16))


def _check(x: Tensor):
    if not HAVE_TRITON:
        raise RuntimeError('scan="kernel" needs the triton package, which is not installed here')
    if not x.is_cuda:
        raise RuntimeError('scan="kernel" needs a CUDA tensor; use scan="fast" or "ref" on CPU')
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError(f'scan="kernel" supports fp16 and fp32 inputs, got {x.dtype}')
    if x.numel() >= 2**31:
        raise ValueError("scan=\"kernel\" uses int32 offsets: b*l*d must be below 2**31")


class _KernelScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, A, B, C, D, h0, b_disc, chunk):
        _check(x)
        with torch.cuda.device(x.device):          # Triton launches on the current device, which may not be x's
            return _KernelScan._forward(ctx, x, delta, A, B, C, D, h0, b_disc, chunk)

    @staticmethod
    def _forward(ctx, x, delta, A, B, C, D, h0, b_disc, chunk):
        b, l, d = x.shape
        if min(b, l, d) < 1:
            raise ValueError("scan=\"kernel\" needs b, l, d >= 1")
        n = A.shape[-1]
        x, delta, B, C = (t.contiguous() for t in (x, delta, B, C))
        A32, D32 = A.float().contiguous(), D.float().contiguous()
        h0c = None if h0 is None else h0.float().contiguous()
        chunk = min(chunk, l)                      # a chunk longer than the sequence only wastes scratch
        nch = -(-l // chunk)
        bd, bn, warps = _launch_params(n)
        if b * nch * d * n >= 2**31 or b * triton.cdiv(d, bd) * chunk * bd * bn >= 2**31:
            raise ValueError("scan=\"kernel\": bounds or scratch buffer would need int32-overflowing offsets; use a smaller chunk")
        y = torch.empty_like(x)
        h_last = torch.empty(b, d, n, device=x.device, dtype=torch.float32)
        bounds = torch.empty(b, nch, d, n, device=x.device, dtype=torch.float32)
        grid = (b, triton.cdiv(d, bd))
        _fwd_kernel[grid](x, delta, A32, B, C, D32, h0c if h0c is not None else A32, y, h_last, bounds,
                          l, d, n, nch, HAS_H0=h0 is not None, ZOH=b_disc == "zoh", K=chunk, BD=bd, BN=bn,
                          num_warps=warps)
        ctx.save_for_backward(x, delta, A, B, C, D, bounds)
        ctx.cfg = (b_disc, chunk, h0 is not None, None if h0 is None else h0.dtype)
        return y, h_last

    @staticmethod
    @once_differentiable
    def backward(ctx, gy, gh):
        with torch.cuda.device(ctx.saved_tensors[0].device):
            return _KernelScan._backward(ctx, gy, gh)

    @staticmethod
    def _backward(ctx, gy, gh):
        x, delta, A, B, C, D, bounds = ctx.saved_tensors
        b_disc, chunk, has_h0, h0_dtype = ctx.cfg
        chunk = min(chunk, x.shape[1])
        b, l, d = x.shape
        n = A.shape[-1]
        nch = bounds.shape[1]
        bd, bn, warps = _launch_params(n)
        npd = triton.cdiv(d, bd)
        f32 = dict(device=x.device, dtype=torch.float32)
        gy = gy.contiguous()
        gh = torch.zeros(b, d, n, **f32) if gh is None else gh.float().contiguous()
        scratch = torch.empty(b * npd * chunk * bd * bn, **f32)
        dx, ddelta = torch.empty(b, l, d, **f32), torch.empty(b, l, d, **f32)
        dB, dC = torch.zeros(b, l, n, **f32), torch.zeros(b, l, n, **f32)          # filled with atomic_add
        dA_part, dD_part, dh0 = torch.empty(b, d, n, **f32), torch.empty(b, d, **f32), torch.empty(b, d, n, **f32)
        _bwd_kernel[(b, npd)](x, delta, A.float().contiguous(), B, C, D.float().contiguous(), bounds, gy, gh, scratch,
                              dx, ddelta, dB, dC, dA_part, dD_part, dh0, l, d, n, nch, npd,
                              ZOH=b_disc == "zoh", K=chunk, BD=bd, BN=bn, num_warps=warps)
        grads = [dx.to(x.dtype), ddelta.to(delta.dtype), dA_part.sum(0).to(A.dtype), dB.to(B.dtype), dC.to(C.dtype),
                 dD_part.sum(0).to(D.dtype)]
        grads = [g if need else None for g, need in zip(grads, ctx.needs_input_grad[:6])]
        dh0 = dh0.to(h0_dtype) if has_h0 and ctx.needs_input_grad[6] else None
        return (*grads, dh0, None, None)


def selective_scan_triton(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor,
                          h0: Tensor | None = None, b_disc: str = "euler",
                          chunk: int = DEFAULT_CHUNK) -> tuple[Tensor, Tensor]:
    """Same contract as selective_scan_ref; CUDA only, fp16 or fp32 inputs, fp32 state."""
    if b_disc not in ("euler", "zoh"):
        raise ValueError(f"unknown b_disc {b_disc!r}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    return _KernelScan.apply(x, delta, A, B, C, D, h0, b_disc, chunk)
