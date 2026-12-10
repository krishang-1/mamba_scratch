"""Job A: what does the Kaggle T4 environment support? Runs on Kaggle, not on the laptop.

Records versions, runs the repo's tests and the fast-scan parity on cuda, compiles three small Triton
kernels (vector add; time recurrence h = a*h + b in fp32 and with fp16 inputs), checks for nvcc and builds a
trivial torch CUDA extension. Every step is wrapped so one failure does not hide the others.
Results: /kaggle/working/job_a_results.json (also printed). Self-imposed limit: 15 minutes.
"""
import base64, io, json, os, shutil, subprocess, sys, time, traceback, zipfile

T0 = time.time()
LIMIT_S = 15 * 60
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
R = {}


def step(name):
    def deco(fn):
        if time.time() - T0 > LIMIT_S:
            R[name] = {"status": "skipped: time limit"}
            return fn
        t = time.time()
        try:
            R[name] = {"status": "ok", **(fn() or {})}
        except BaseException as e:
            R[name] = {"status": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        R[name]["seconds"] = round(time.time() - t, 2)
        print(name, json.dumps(R[name])[:600], flush=True)
        return fn
    return deco


def unpack():
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
    shutil.rmtree(REPO, ignore_errors=True)
    z.extractall(REPO)


@step("environment")
def _():
    import torch
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        out["gpu_count"] = torch.cuda.device_count()
        out["gpu"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        out["smem_per_block_optin_kb"] = torch.cuda.get_device_properties(0).shared_memory_per_block_optin // 1024
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception as e:
        out["triton"] = f"import failed: {e}"
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
    except OSError as e:
        out["nvidia_smi"] = f"unavailable: {e}"
    return out


unpack()
os.chdir(REPO)
sys.path.insert(0, REPO)


@step("pytest_suite")
def _():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--maxfail=20"],
                       capture_output=True, text=True, timeout=600, cwd=REPO)
    return {"returncode": r.returncode, "tail": r.stdout[-1500:]}


@step("fast_scan_on_cuda_vs_ref")
def _():
    """Tests are CPU-only, so run the scan comparison on the GPU here. fast on cuda vs ref on cuda, fp32 and fp64."""
    import torch
    from mamba.ssm_ref import selective_scan_ref
    from mamba.ssm_scan import selective_scan_fast
    out = {}
    for dtype in (torch.float64, torch.float32):
        for b_disc in ("euler", "zoh"):
            torch.manual_seed(0)
            b, l, d, n = 2, 200, 8, 16
            mk = lambda *s: torch.randn(*s, dtype=dtype, device="cuda")
            x, B, C, D = mk(b, l, d), mk(b, l, n), mk(b, l, n), mk(d)
            delta = torch.exp(torch.empty(b, l, d, dtype=dtype, device="cuda").uniform_(-7, 0))
            A = -torch.exp(torch.empty(d, n, dtype=dtype, device="cuda").uniform_(-1, 2.5))
            gy = mk(b, l, d)
            grads = []
            for fn in (selective_scan_ref, selective_scan_fast):
                ins = [t.clone().requires_grad_() for t in (x, delta, A, B, C, D)]
                y, h = fn(*ins, b_disc=b_disc)
                ((y * gy).sum() + h.sum()).backward()
                grads.append((y.detach(), h.detach(), [t.grad for t in ins]))
            rel = lambda a, r: ((a - r).norm() / r.norm()).item()
            errs = [rel(grads[1][0], grads[0][0]), rel(grads[1][1], grads[0][1])] + [rel(a, r) for a, r in zip(grads[1][2], grads[0][2])]
            out[f"{str(dtype)[6:]}_{b_disc}_max_rel_err"] = max(errs)
    return out


@step("triton_vector_add")
def _():
    import torch, triton, triton.language as tl

    @triton.jit
    def add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)

    n = 100_003
    x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    o = torch.empty_like(x)
    add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    return {"max_abs_err": (o - (x + y)).abs().max().item()}


def _recurrence(dtype):
    import torch, triton, triton.language as tl

    @triton.jit
    def rec(a_ptr, b_ptr, h0_ptr, o_ptr, T, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        h = tl.load(h0_ptr + i, mask=m, other=0.0)
        for t in range(T):          # loop-carried dependence, state in registers, fp32
            a = tl.load(a_ptr + t * N + i, mask=m, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + t * N + i, mask=m, other=0.0).to(tl.float32)
            h = a * h + b
            tl.store(o_ptr + t * N + i, h, mask=m)

    T, N = 500, 3000
    a = torch.rand(T, N, device="cuda").to(dtype)          # in (0,1) like exp(delta A)
    b = torch.randn(T, N, device="cuda").to(dtype)
    h0 = torch.randn(N, device="cuda")
    o = torch.empty(T, N, device="cuda", dtype=torch.float32)
    rec[(triton.cdiv(N, 256),)](a, b, h0, o, T, N, BLOCK=256)
    torch.cuda.synchronize()
    h, exp = h0.clone(), []
    for t in range(T):        # reference from the same rounded inputs, fp32
        h = a[t].float() * h + b[t].float()
        exp.append(h)
    exp = torch.stack(exp)
    return {"max_abs_err": (o - exp).abs().max().item(), "rel_err": ((o - exp).norm() / exp.norm()).item(),
            "finite": bool(torch.isfinite(o).all())}


@step("triton_recurrence_fp32")
def _():
    import torch
    return _recurrence(torch.float32)


@step("triton_recurrence_fp16_inputs")
def _():
    import torch
    return _recurrence(torch.float16)


@step("nvcc")
def _():
    path = shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc",) if os.path.exists(p)), None)
    out = {"path": path}
    if path:
        out["version"] = subprocess.run([path, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return out


@step("cpp_extension_cuda")
def _():
    import torch
    from torch.utils.cpp_extension import load_inline
    cuda_src = """
    __global__ void k(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = 2.f * x[i]; }
    torch::Tensor twice(torch::Tensor x) { auto y = torch::empty_like(x); int n = x.numel();
        k<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n); return y; }
    """
    mod = load_inline("twice_ext", cpp_sources="torch::Tensor twice(torch::Tensor x);", cuda_sources=cuda_src,
                      functions=["twice"], verbose=False)
    x = torch.randn(1000, device="cuda")
    return {"max_abs_err": (mod.twice(x) - 2 * x).abs().max().item()}


R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_a_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
