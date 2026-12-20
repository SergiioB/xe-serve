# Agent Upgrade Guide — `xe-serve v0.17.1`

> **Mandatory hotfix 0-spill kernel pack (`xe-serve-kernels-v0.17.1.tar.gz`, SHA-256 `416a98496b190d6c105ac072987fbc123a407146fcd5d24b6a26991cd7269b7b`):** `111` required files (`37` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `120` files total with optional `qwen3_verify_shared_kv`, `xe2_ops_decode128`, and `qwen4_tree`; `1,084` unique kernels, `0 B` spill across `bmg_g21` & `bmg_g31`, `0/40` `.spv` declaring `OpCapability Float64`).
> Run `./install.sh --install-bin` (or `bash kernels/build_all.sh` locally with `ocloc`) immediately if upgrading from `v0.17.0` or earlier. For all `v0.17.0` architectural additions (Meta Muse Glimmer 1.5 `30B`, Cascade-3 XML tools, heterogeneous `--devices` / `--pp auto`, Zero-D2H GPU grammar bitmask, `Q4VramRadixCache`, `DenseBatchScheduler v2`, `P4DX v1`), see **[`docs/AGENT-UPGRADE-v0.17.0.md`](AGENT-UPGRADE-v0.17.0.md)**.

---

## 1. Upgrade in One Command

```bash
git pull --ff-only
./install.sh --install-bin
xe-serve --version
```

Verify `--version` reports `0.17.1` and kernel pack `v0.17.1` (`416a98496b19...`).

---

## 2. What Changed in `v0.17.1`

### 1. Critical IGC `libigc2 2.28.4` (`ze_info 1.73`) `intel_sub_group_2d_block_write` Prefill Fix (P0)
- **Root cause:** Under `ocloc 26.05` / `libigc2 2.28.4` (`ze_info 1.73`), passing `(private ushort*)&vec` (the address of an OpenCL vector such as `ushort8` or `short8`) instead of a scalar C array (`ushort arr[8]`) to `intel_sub_group_2d_block_write_16b_8r16x1c` compiles with `0 B` spills and zero warnings, yet miscompiles per-lane GRF store layout — corrupting `M >= 32` prefill outputs (`[tokens] 0 0 0 0` / NaN on Mistral 5 / NemoChonk prompts `M >= 32`, including tool-calling prompts, and affected `M >= 32` WY/XMX prefill tiles).
- **Complete repo-wide fix (`13/13` sites across `4` kernel sources, `0 B` spill verified on `bmg_g21` & `bmg_g31`):**
  - `kernels/nemochonk_ops.cl` (`6` sites: `NC_NT256_ST_COL`, `nc_gdp_wy_prep_c16` `qko`/`wo`/`uo`, `NC_W1_ST_COL`, `NC_W1D_ST_COL`)
  - `kernels/qwen4_ops.cl` (`4` sites: `qwen4_gdn_wy_prep_c64` `qd`, `qwen4_gdn_wy_recur_c64` `oa`/`ob`, `qwen4_gdn_wy_prep_c64_fused` `qd`)
  - `kernels/hf_int4_kernels.cl` (`2` sites: `DEFINE_HF_DPAS_TALL` and `DEFINE_HF_DPAS_SMALLM_SLM` `out_bf`)
  - `kernels/xebit3_kernels.cl` (`1` site: `DEFINE_XEBIT3_DPAS_TALL128` `out_bf`)
- **Permanent static Gate 19 (`tests/audit_static.py`):** `check_igc_2d_block_vector_ptr_bug()` parses every `intel_sub_group_2d_block_{write,read}*` call across `kernels/*.{cl,h}` and fails closed on any pointer cast `(private ...)*`, address-of non-array `&vec`, or OpenCL vector variable passed as a 2D block tile buffer.

### 2. Built-in C++20 `xe-serve bench` Client (`src/xecores_bench.{hpp,cpp}`)
- Native zero-Python `xe-serve bench` command built directly into `xe-serve`: auto-detects model, version, topology (`1x`, `tp2`, `pp2`, `ep2`), and active Intel Arc GPUs from `/health` + Level-Zero, enforces real model-card sampling (`0 < temperature <= 2.0`), runs deterministic passkey NIAH + non-loop coherence viability (`--check-viability`), writes local `xecores-results.json`, and uploads to `https://xecores.com/results` only when `--submit` is explicitly passed.

```bash
# Local dry-run benchmark + passkey/coherence viability receipt (nothing uploaded without --submit)
xe-serve bench --endpoint http://127.0.0.1:8000/v1 \
  --concurrency c1,c4 --kv-quant int8 --check-viability --output xecores-results.json
```
