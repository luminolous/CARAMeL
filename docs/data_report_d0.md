> Salinan referensi laporan data D0 (`CARAMeL-data-audit/data_report.md`, 14 November 2026). Jangan diedit di sini.

# data_report.md — D0 (audit data) — Bash Only mini-SWE-agent v2

> Audit awal disusun 20–21 Oktober 2026 (§1–§13). Pemrosesan task 01–08 dikerjakan 2 November 2026 (§14–§21). Laporan final D0: 2 November 2026.
> Semua angka berasal dari file/API yang dibaca pada tanggal itu. Sumber tiap angka ada di bagian masing-masing dan dirangkum di §21. "tidak diketahui" / "tidak diverifikasi" berarti memang tidak bisa dipastikan.
> Kode di `scripts/` dan `src/`; tabel mentah di `data/interim/` dan `data/manifest/`; tabel olahan di `data/processed/`.

---

## 0. Ringkasan satu halaman (untuk pembimbing)

**Status D0: semua G1–G10 lolos atau lolos dengan catatan untuk pool utama.** E0 bisa dimulai setelah keputusan `USULAN` di bawah disetujui. Checklist lengkap: `.agents/checklists/d0-exit-gates.md`.

| # | Kriteria | Status | Catatan singkat |
|---|---|---|---|
| G1 | ≥ 8 model, scaffold dan versi mayor sama | **lolos** | 12 agent mini-SWE-agent v2.0.0 |
| G2 | cakupan ≥ 90% | **lolos** | 12/12 agent 500/500 task; pool aux v2.4.2 gagal (88,2%), tidak dipakai |
| G3 | 100% run berlabel harness | **lolos dengan catatan** | 5.998/6.000; 2 run sonnet `label_missing` (Docker tidak ada, fallback K5) |
| G4 | ≥ 98% run lengkap | **lolos** | terendah gemini-3-pro 98,2%; 11 run tidak lengkap (infra) |
| G5 | 100% step punya token | **lolos** | 305.972/305.972 step, `tokens_source = log` |
| G6 | biaya USD vs log ≤ 5% | **lolos dengan catatan** | 9/12 median 0,00%; deepseek, kimi, minimax di atas 5% karena routing OpenRouter (K23) |
| G7 | resolve rate ±1 pp | **lolos** | 11 agent ≤ 0,4 pp; gemini-3-pro tepat +1,0 pp |
| G8 | tanpa kebocoran | **lolos dengan catatan** | level data; 61 run kandidat lewat riwayat git; level fitur diuji di E0 |
| G9 | lisensi tercatat | **lolos dengan catatan** | tercatat 100% sumber; izin pakai pool utama tidak dinyatakan (K20 `USULAN`) |
| G10 | ≥ 29 / ≥ 59 sukses per fold kalibrasi | **lolos** | pooling ≥ 448 di 72/72 fold; agent uji saja cukup untuk 0,90, tidak untuk 0,95 |

**Angka kunci pool utama** (`data/interim/d0_08/key_numbers.csv`, `scripts/d0_08_key_numbers.py`):
- 12 agent × 500 task = **6.000 run**, **305.972 step** (median 45 step per run); 4.277 sukses dari 5.998 run berlabel (71,3%).
- Run tidak dipakai Success Head: 17 (15 `infra_error`, 2 `label_missing`); semua 6.000 run dipakai Remaining-Cost Head. Run < 10 step: 78 (dipertahankan, K10).
- Token: 7,11 miliar `tokens_in`, 83,5 juta `tokens_out`. Biaya tercatat US$2.666,54 (≈ Rp 48,37 juta dengan JISDOR 30 Oktober 2026, Rp 18.138,00); USD dari harga resmi US$2.667,97; tanpa caching US$9.962,73 (§16).
- Ruang penghematan: run gagal memakan 40,6% token dan 37,9% USD; batas atas O-outcome 39,2% token di k = 10 (§20).
- Pool aux (gemini-3-5-flash v2.4.2): 441 run, 19.514 step, tidak dipakai training/kalibrasi/uji utama (K3).
- Dikeluarkan: entri `gpt-5-2-codex` (trajektori duplikat `gpt-5-2-high`, K2). Tidak ada run lain yang dibuang (`data/manifest/exclusions.csv`).

**Keputusan yang perlu disetujui pembimbing** (detail §11):
1. K18 — grup split LOAO = `agent_id` (`USULAN`).
2. K19 — parameter split: seed 20261102, GroupKFold(5) pada `instance_id` untuk P2, fold kalibrasi 15% task terstratifikasi per repo; undian kalibrasi dipakai bersama per task fold (`USULAN`).
3. K20 — lisensi: riset internal, yang dirilis hanya kode, daftar entri, daftar `instance_id`, dan statistik agregat (`USULAN`). Pertanyaan ke pengelola SWE-bench hanya bisa dikirim oleh user.
4. Terbuka, tidak mendesak: `tokens_out` gemini-3-5-flash ditambah reasoning (pool aux saja); flag `history_leak_candidate` untuk 61 run; parameter detektor penyimpangan (sementara sampai E8).

**Risiko untuk E0:**
- **Shortcut identitas task.** Resolve rate task di 11 agent lain memberi AUROC median 0,949; 202 task selalu sukses dan 52 selalu gagal. P2 dan baseline identitas task wajib dilaporkan.
- **Skala biaya beda sampai 15× antar agent.** Korelasi biaya kumulatif dengan sisa biaya hanya ada di dalam agent; tanpa normalisasi per agent, P1 bisa gagal transfer.
- **Sisa biaya sangat miring** (skew ≈ 3,2; P90/P10 11–64× di run yang mirip). Kuantil sisa biaya lebih aman daripada mean.
- **Kalibrasi agent uji saja tidak cukup untuk 0,95** (31–58 sukses per fold). Target 0,95 butuh pooling.
- **USD agent OpenRouter ≠ tagihan nyata** (K23), dan harga diambil per 2 November 2026, bukan tanggal run.
- **Sinyal perilaku sederhana lemah** (uplift P(sukses) 0,09–0,11; detektor penyimpangan hampir tidak membedakan outcome). Fitur prefix harus membuktikan nilai di atas baseline.
- **Klasifikasi aksi/observasi heuristik** (regex di `configs/`), sudah diperiksa visual pada 69 run dan diperbaiki (K24).

---

## 1. D0.1 — Status data EarlyEval

Dicek 20 Oktober 2026.

| Tempat dicek | Cara | Hasil |
|---|---|---|
| arXiv 2609.02783 (abs page) | WebFetch | Paper ada: "EarlyEval: Cheaper Agent Evaluation via Early Outcome Prediction", v1 diajukan 2 Sep 2026, penulis Yuling Shi, Zhensu Sun, Junsen Dong, Chengcheng Wan, David Lo, Xiaodong Gu. Kolom komentar hanya menyebut tautan GitHub. Tidak ada tautan HF/Zenodo. Versi lain tidak ada (hanya v1). |
| GitHub `inphotoo/earlyeval` | Unduh README + API contents | **Code-only release.** README menyatakan parquet trajektori mentah, prefix table, model terlatih, dan cache tokenizer sengaja tidak di-commit. Isi repo: `.github, assets, configs, earlyeval, examples, reporting, scripts, LICENSE, README.md`, dll. Reproduksi meminta pengguna menyediakan sendiri `SWE_PARQUET_DIR`. |
| Hugging Face | API search: `earlyeval`, `inphotoo`, `early-eval`, judul paper (models, datasets, spaces), `author=inphotoo`; halaman paper `api/papers/2609.02783` dan `api/arxiv/2609.02783/repos` | **Tidak ada** dataset atau model. `linkedDatasets` kosong. Satu-satunya hasil terkait adalah Space pihak ketiga (`tardellirs/paper-pulse`) yang tidak relevan. |
| Zenodo | API search: `earlyeval`, `"EarlyEval" agent`, judul paper | **Tidak ada** rekaman yang cocok. Satu hasil muncul tapi tidak relevan (benchmark material ternary oxide). |
| Supplementary / halaman ICSE | — | **Tidak diverifikasi.** Saya tidak menemukan tautan ke halaman konferensi di arXiv/HF/GitHub, dan tidak mencari lebih jauh di luar itu. |
| figshare | — | **Tidak diperiksa.** |

**Fakta dari README EarlyEval tentang pool SWE:** SWE-bench Verified, 500 task, **16 agent**, **7.805 trajektori**, satu scaffold (mini-SWE-agent) dengan 16 base LLM.
Pernyataan eksplisit bahwa pool ini berasal dari leaderboard Bash Only **tidak ada** di README. Itu masih dugaan, tidak diverifikasi. Alasan dugaannya: satu scaffold mini-SWE-agent, 500 task Verified, belasan model.

**Kesimpulan D0.1:** data trajektori EarlyEval tidak tersedia publik. Pool yang sama hanya bisa direkonstruksi jika penulis memberi daftar submission. Langkah email ke penulis korespondensi (DATA_AUDIT §1) **belum dilakukan**. Saya tidak mengirim email apa pun.

---

## 2. D0.2 — Inventaris sumber kandidat

### 2.1 Tabel inventaris

| Sumber | Scaffold + versi | Model | #run | #task | Resolve rate | Usage per call? | Cached tokens? | Lisensi | Akses |
|---|---|---|---|---|---|---|---|---|---|
| **SWE-bench Bash Only** (repo `SWE-bench/experiments` + bucket publik `s3://swe-bench-submissions/bash-only/`) | mini-SWE-agent. Versi di nama folder: v0.0.0 (5 entri), v1.x (29 entri), v2.0.0 (13 entri), v2.4.2 (1 entri). Rincian di §2.2 | 48 entri (rincian §2.2). 14 entri di versi mayor 2 | Satu run per task per entri (`attempts: 1`). Lihat §2.2 untuk jumlah file per entri. Total sekitar 48 × 500, dengan beberapa entri tidak lengkap (§2.2) | 500 (task Verified) di sebagian besar entri | Nilai leaderboard dari `metadata.yaml`, lihat §2.2 (rentang 9,0%–76,8%). Untuk grup v2 sudah dicocokkan dengan label (§8) | **Tergantung versi.** Sampel v1.0.0 dan v1.7.0: **tidak ada**. Sampel v1.17.2: ada. Grup v2: **ada di 100% step** pada semua trajektori yang diparsing (§7) | **Ada di sampel yang punya usage** (`cached_tokens`; Claude juga `cache_read_input_tokens`/`cache_creation_input_tokens`) | **Tidak dinyatakan.** Repo tidak punya file LICENSE, GitHub API `license: null`. Lisensi repo submitter tidak diperiksa. mini-SWE-agent (kode) MIT | HTTPS anonim ke bucket publik, atau `python -m analysis.download_logs`. **Tanpa kredensial AWS** (diverifikasi) |
| **`nvidia/Open-SWE-Traces`** | OpenHands (v0.53.0 disebut untuk v1.0), SWE-agent, mini-SWE-agent. Versi scaffold lain tidak disebut. Dataset punya versi sendiri v1.0 / v1.1 / v1.2 | Per versi dataset: v1.0 = 2 model (MiniMax-M2.5, Qwen3.5-122B); v1.1 = 3 (DeepSeek-V4-Flash-0731, Qwen3.6-27B, per scaffold tidak semuanya ada); v1.2 = 2 (Qwen3.8-27B, Qwen3.8-Flash-Next). Maksimal 2 model per scaffold dan versi | Menurut `data_distribution.md`: v1.0 = 151.219; v1.1 = 263.226; v1.2 = 263.371 trajektori (angka dari dokumen dataset, tidak dihitung ulang dari parquet) | **Bukan SWE-bench Verified.** Task dari Scale-SWE dan SWE-rebench-V2 (contoh `python-distro_distro_pr145`) | Resolved/Unresolved/Unknown per kategori ada di `data_distribution.md` (belum dirangkum) | **Tidak ada** di skema README. Kolom: `instance_id, repo, license, language, trajectory_id, messages, tools, resolved, metadata, hf_dataset_name`. Kunci pesan di sampel: `content, reasoning_content, role, tool_calls`. Tidak ada kolom usage | **Tidak ada** | CC-BY-4.0 (kartu dataset dan README) | HF. Total sekitar 61,9 GB (288 file), tidak diunduh. Sampel: 10 baris dari datasets-server |
| **`nebius/SWE-rebench-openhands-trajectories`** | OpenHands v0.54.0 | 1 model: Qwen3-Coder-480B-A35B-Instruct | 67.074 trajektori (angka README, tidak dihitung dari parquet) | Task SWE-rebench (1.823 repo, 3.792 issue resolved menurut README), **bukan Verified** | 32.161 sukses dari 67.074 = 47,95% (dihitung dari angka README) | **Tidak ada** (kolom `trajectory` hanya role/content/tool_calls/name/tool_call_id) | **Tidak ada** | CC-BY-4.0 (kartu dataset; file LICENSE ada di repo) | HF, satu file `trajectories.parquet` ±2,08 GB, tidak diunduh. Sampel: 10 baris dari datasets-server (sel panjang terpotong) |
| **Koleksi komunitas HF**: `tarsur385/swev-trm-trajectories-25models` | Format mini-SWE-agent kanonik (`adapter: toolcall`). **Versi scaffold tidak disebut** | 25 model (rincian di README dataset) | 12.473 (train 10.107 + val 2.366, menurut README) | 500 (405 train + 95 val, task-disjoint) | (6.108+1.440) positif dari 12.473 = 60,5% (dihitung dari angka README) | **Tidak ada** di skema README (hanya `messages`, `n_steps`, `reward`) | **Tidak ada** | MIT (kartu dataset) | HF, 2 file JSON, ±929 MB. README saja yang dibaca, data tidak diunduh |

### 2.2 Rincian entri SWE-bench Bash Only

Sumber: `metadata.yaml` di `evaluation/verified/` (clone shallow commit `40f164d5`, tanggal commit 2026-09-03) dan listing S3 anonim tanggal 2026-10-20.
Kolom "resolve" adalah nilai `info.resolved` dari `metadata.yaml`, bukan hasil hitung ulang saya.
Kolom "calls" adalah `info.instance_calls` (rata-rata panggilan API per run).
"traj" dan "log" adalah jumlah folder instance di S3 `trajs/` dan `logs/`, bukan jumlah file.

| Entri (folder) | Resolve (%) | Calls | Reasoning | traj / log |
|---|---|---|---|---|
| 20250720_mini-v0.0.0-Llama-4-Maverick-17B-Instruct | 21,04 | 48,1 | — | 500 / 499 |
| 20250720_mini-v0.0.0-Llama-4-Scout-17B-Instruct | 9,06 | 29,2 | — | 500 / 496 |
| 20250720_mini-v0.0.0-claude-3-7-sonnet-20250219 | 52,8 | 34,7 | — | 500 / **98** |
| 20250720_mini-v0.0.0-gpt-4o-2024-11-20 | 21,62 | 63,1 | — | 500 / 495 |
| 20250720_mini-v0.0.0_gpt-4.1-mini-2025-04-14 | 23,94 | 89,2 | — | 500 / **0** |
| 20250726_mini-v1.0.0_claude-sonnet-4-20250514 | 64,93 | 37,2 | — | 500 / 499 |
| 20250726_mini-v1.0.0_gemini-2.0-flash | 13,52 | 0,0 | — | **0** / 488 |
| 20250726_mini-v1.0.0_gemini-2.5-flash | 28,73 | 26,6 | — | 500 / 419 |
| 20250726_mini-v1.0.0_gemini-2.5-pro | 53,6 | 20,5 | — | 500 / 498 |
| 20250726_mini-v1.0.0_gpt-4.1-2025-04-14 | 39,58 | 19,5 | — | 500 / **0** |
| 20250726_mini-v1.0.0_o3-2025-04-16 | 58,4 | 24,7 | — | 500 / 500 |
| 20250726_mini-v1.0.0_o4-mini-2025-04-16 | 45,0 | 23,3 | — | 500 / 499 |
| 20250802_mini-v1.0.0_claude-4-opus-20250514 | 67,6 | 31,1 | — | 500 / 500 |
| 20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct | 55,4 | 64,8 | — | 500 / 499 |
| 20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct | 9,0 | 48,2 | — | 500 / 496 |
| 20250807_mini-v1.7.0_gpt-5 | 65,0 | 13,2 | medium | 500 / 500 |
| 20250807_mini-v1.7.0_gpt-5-mini | 59,8 | 14,5 | medium | 500 / 500 |
| 20250807_mini-v1.7.0_gpt-5-nano | 34,8 | 39,8 | medium | 500 / 500 |
| 20250807_mini-v1.7.0_gpt-oss-120b | 26,0 | 27,6 | — | 500 / 495 |
| 20250807_mini-v1.7.0_kimi-k2-instruct | 43,8 | 37,5 | — | 500 / 498 |
| 20250822_mini-v1.9.1_glm-4.5 | 54,2 | 40,2 | — | 500 / 498 |
| 20250929_mini-v1.13.3_sonnet-4-5-20250929 | 70,6 | 51,0 | — | 500 / 500 |
| 20251118_mini-v1.15.0_gemini-3-pro-preview-20251118 | 74,2 | 40,3 | — | 500 / 500 |
| 20251120_mini-v1.15.0_gpt-5.1-2025-11-13 | 66,0 | 21,0 | medium | 500 / 500 |
| 20251124_mini-v1.16.0_claude-opus-4-5-20251101 | 74,4 | 38,0 | medium | 500 / 500 |
| 20251124_mini-v1.16.0_gpt-5.1-codex | 66,0 | 23,9 | medium | 500 / 500 |
| 20251124_mini-v1.17.0_minimax-m2 | 61,0 | 74,1 | — | 500 / 500 |
| 20251201_mini-v1.17.1_deepseek-v3.2-reasoner | 60,0 | 46,4 | — | 500 / 500 |
| 20251201_mini-v1.17.1_glm-4.6 | 55,4 | 49,3 | — | 500 / 499 |
| 20251209_mini-v1.17.2_devstral-2512 | 53,8 | 75,1 | — | 500 / 500 |
| 20251209_mini-v1.17.2_devstral-small-2512 | 56,4 | 86,9 | — | 500 / 500 |
| 20251210_mini-v1.17.2_kimi-k2-thinking | 63,4 | 46,8 | — | 500 / 500 |
| 20251211_mini-v1.17.2_gpt-5.2-2025-12-11 | 69,0 | 16,3 | — | 500 / 500 |
| 20251211_mini-v1.17.2_gpt-5.2-2025-12-11-high | 71,8 | 19,8 | high | 500 / 500 |
| 20260217_mini-v2.0.0_claude-4-5-haiku-high | 66,6 | 66,2 | high | 500 / 500 |
| 20260217_mini-v2.0.0_claude-4-5-opus-high | 76,8 | 32,9 | high | 500 / 500 |
| 20260217_mini-v2.0.0_claude-4-5-sonnet-high | 71,4 | 48,3 | high | 500 / 500 |
| 20260217_mini-v2.0.0_claude-4-6-opus | 75,6 | 28,9 | — | 500 / 500 |
| 20260217_mini-v2.0.0_deepseek-3-2-high | 70,0 | 88,5 | high | 500 / 500 |
| 20260217_mini-v2.0.0_gemini-3-flash-high | 75,8 | 56,1 | high | 500 / 500 |
| 20260217_mini-v2.0.0_glm-5-high | 72,8 | 76,2 | high | 500 / 500 |
| 20260217_mini-v2.0.0_gpt-5-2-high | 72,8 | 35,0 | high | 500 / 500 |
| 20260217_mini-v2.0.0_gpt-5-mini | 56,2 | 20,3 | (medium di config sampel) | 500 / 500 |
| 20260217_mini-v2.0.0_kimi-k2-5-high | 70,8 | 51,2 | high | 500 / 500 |
| 20260217_mini-v2.0.0_minimax-2-5-high | 75,8 | 60,5 | high | 500 / 500 |
| 20260219_mini-v2.0.0_gpt-5-2-codex | 72,8 | 28,1 | — | 500 / 500 |
| 20260226_mini-v2.0.0_gemini-3-pro-high | 69,6 | 51,3 | high | 500 / 500 |
| 20260901_mini-v2.4.2_gemini-3-5-flash | 71,8 | 39,0 | medium | **tidak diverifikasi** (artefak di GitHub submitter `john-b-yang/...`, tidak diakses) |

Catatan angka:
- Listing S3 `trajs/` dan `logs/` di banyak entri menunjukkan 501 prefix. Satu prefix ekstra adalah `sb-cli-reports/` (dicek hanya pada `gpt-5-mini` v2), bukan instance. Pada kolom traj/log di tabel, saya menulis 500 untuk entri yang menunjukkan 501 dengan asumsi prefix ekstra yang sama; ini hanya diverifikasi pada satu entri.
- Ada **7 entri non-mini** (scaffold lain, misalnya SAGE, FrogMini, live-SWE-agent) yang tidak dimasukkan. Itu bukan mini-SWE-agent.
- `metadata.yaml` entri `gemini-2.0-flash` menulis `mini-swe-agent_version: 0.0.0` padahal nama folder v1.0.0. Metadata dan nama folder tidak selalu konsisten.
- Di entri `v2.0.0`, trajektori sampel memuat `info.mini_version: 2.1.0`, bukan 2.0.0. Jadi versi sebenarnya per trajektori harus dibaca dari file, bukan nama folder.
- `gemini-2.0-flash` (v1.0.0): 0 trajektori di S3. `gpt-4.1` v1.0.0 dan `gpt-4.1-mini` v0.0.0: 0 folder `logs/` sehingga tidak ada `report.json` per instance di S3. `claude-3-7-sonnet` v0.0.0: hanya 98 log.
- Repo `experiments` hanya menyimpan `results/` (daftar resolved) untuk 1 entri (`gemini-3-5-flash`). Untuk entri lain, label per instance harus diambil dari `logs/<instance>/report.json` di S3, atau dari `per_instance_details.json` (ada di repo untuk entri v2.x yang saya cek; field `resolved`, `cost`, `api_calls`). Entri tanpa log lengkap (daftar di atas) **belum punya sumber label G3** yang terverifikasi.

### 2.3 Hasil pemeriksaan format sampel Bash Only

File sampel disimpan di `data/raw/bash-only/<entri>/` (tidak diubah). Dibaca dengan `python -I`.

| Sampel | Format | Usage per call | Cached tokens | Catatan |
|---|---|---|---|---|
| `20250726_mini-v1.0.0_gpt-4.1` (1 traj) | `.traj.json`, kunci: `info, messages, instance_id`. Pesan hanya `role, content` | **Tidak ada** | Tidak ada | `info.model_stats` hanya `instance_cost` dan `api_calls` (111 panggilan, 111 pesan assistant) |
| `20250807_mini-v1.7.0_gpt-5-mini` (2 traj + 2 report) | `trajectory_format: mini-swe-agent-1`, `mini_version 1.7.0` | **Tidak ada** | Tidak ada | `model_stats` ada. `report.json` memuat `resolved`, `tests_status` |
| `20251211_mini-v1.17.2_gpt-5.2` (1 traj) | `mini-swe-agent-1`, `mini_version 1.17.2` | **Ada**, di `messages[].extra.response.usage` untuk 8 dari 8 panggilan | `prompt_tokens_details.cached_tokens` ada (bernilai 0 pada contoh), `reasoning_tokens` ada | Pesan assistant punya `timestamp` |
| `20260217_mini-v2.0.0_gpt-5-mini` (2 traj + 2 report) | `mini-swe-agent-1.1`, `mini_version 2.1.0`. Pesan berupa objek respons OpenAI Responses API mentah | **Ada**, di `messages[].usage` (`input_tokens`, `output_tokens`), 12/12 dan 15/15 panggilan | `input_tokens_details.cached_tokens` ada (contoh bernilai 8.704) | Pesan **tidak punya `role`**; aksi berupa `function_call_output` |
| `20260217_mini-v2.0.0_claude-4-5-sonnet-high` (1 traj) | `mini-swe-agent-1.1` | **Ada**, 37 dari 37 panggilan (`prompt_tokens`, `completion_tokens`) | `cached_tokens`, `cache_creation_tokens`, `cache_read_input_tokens` | Format pesan gaya LiteLLM (`tool_calls`, `thinking_blocks`) |
| `20260217_mini-v2.0.0_glm-5-high` (1 traj) | `mini-swe-agent-1.1` | **Ada**, 250 dari 250 panggilan, plus `cost` per panggilan | `cached_tokens` ada | Format gaya OpenRouter (`reasoning`, `reasoning_details`) |

**Implikasi:** adapter harus menangani setidaknya tiga bentuk pesan di versi 2.x (Responses API, LiteLLM/Anthropic, OpenRouter) dan dua keluarga versi (tanpa usage di v0.x–v1.7.x sampel, dengan usage di v1.17.2 dan v2.x sampel).
Batas versi tepat tempat usage mulai ada (antara v1.7.0 dan v1.17.2) **tidak diverifikasi**: saya hanya punya tiga titik sampel pada v1.x.

Itu adalah tahap sampel awal (8 `.traj.json`, 4 `report.json` dari entri v0/v1/v2 yang masih berada di `data/raw/bash-only/`). Unduhan penuh grup v2 dan hasil pindaian penuh ada di §7. Entri v0.x dan v1.x tidak diunduh penuh.

---

---

## 3. Keputusan yang dipakai pada tahap ini (dari Anda)

- Pool utama: Bash Only (mini-SWE-agent) versi mayor 2, dari `SWE-bench/experiments` `evaluation/verified/`, artefak dari `assets` tiap entri; tanpa kredensial.
- v2.4.2 (`gemini-3-5-flash`) dipisah dari v2.0.0 sampai config terbukti identik.
- Grup versi ditentukan dari `mini_version` **di dalam trajektori**, bukan nama folder.
- Model sama dengan konfigurasi berbeda = agent terpisah, ditahan bersama di LOAO (grup split = `base_model`).

---

## 4. Inventaris 14 entri v2 (langkah 1) → `data/manifest/sources.csv`

Kolom lengkap ada di CSV (base_model, config model_kwargs, step/cost limit, mini_version metadata vs isi, model_name di trajektori, assets, jumlah task, ada/tidaknya results, report.json, trajs).

| Entri (folder) | base_model (metadata) | Config reasoning (dari config trajektori) | `mini_version` di isi | #task bertrajektori | report.json | results/ di repo |
|---|---|---|---|---|---|---|
| claude-4-5-haiku-high | claude-haiku-4-5-20251001 | reasoning_effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| claude-4-5-opus-high | claude-4-5-opus | reasoning_effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| claude-4-5-sonnet-high | claude-sonnet-4-5-20250929 | reasoning_effort=high | 2.1.0 ×500 | 500 | **498** | tidak |
| claude-4-6-opus | claude-opus-4-6 | thinking.type=adaptive | 2.1.0 ×500 | 500 | 500 | tidak |
| deepseek-3-2-high | deepseek-v3.2 | reasoning.effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| gemini-3-flash-high | gemini-3-flash-preview | reasoning_effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| glm-5-high | glm-5 | reasoning.effort=high | 2.1.0 ×499 + 1 tidak terparsing (§7.3) | 500 | 500 | tidak |
| gpt-5-2-high | gpt-5-2 | reasoning.effort=high, verbosity=medium | 2.1.0 ×500 | 500 | 500 | tidak |
| gpt-5-mini | gpt-5-mini-2025-08-07 | reasoning.effort=medium, verbosity=medium | 2.1.0 ×500 | 500 | 500 | tidak |
| kimi-k2-5-high | kimi-k2.5 | reasoning.effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| minimax-2-5-high | minimax-m2.5 | reasoning.effort=high | 2.1.0 ×500 | 500 | 500 | tidak |
| gpt-5-2-codex (20260219) | gpt-5-2-codex | reasoning.effort=high, verbosity=medium | 2.1.0 ×500 | 500 | 500 | tidak |
| gemini-3-pro-high (20260226) | gemini-3-pro-preview | reasoning_effort=high | **2.1.0 ×492 + 2.2.2 ×8** | 500 | 500 | tidak |
| gemini-3-5-flash (v2.4.2, 20260901) | gemini-3-5-flash | tidak ada kunci reasoning di config (metadata: medium) | 2.4.2 ×441 | **441** | 441 | ya (`results.json`) |

Fakta umum pada semua entri: `step_limit=250`, `cost_limit=3.0` (USD), `temperature=null`, `attempts=1`.
Entri v2.0.0 memakai `assets.trajs` = S3 `swe-bench-submissions/bash-only/...`. Sepuluh dari 13 entri v2.0.0 memiliki `assets.logs: null` di metadata padahal S3 memuat `logs/`; entri v2.4.2 memakai repo `SWE-bench/20260901_mini-v2.4.2_gemini-3-5-flash` (commit `2f6637a2`, sama dengan `commit` di metadata; repo ini pindah dari `john-b-yang/` ke org `SWE-bench/`).
Hanya v2.4.2 punya `results/` (daftar resolved); entri lain memakai `logs/<id>/report.json`.

**G1 berdasarkan `base_model`, bukan jumlah entri:**

| Hitungan | Nilai |
|---|---|
| Entri di folder v2.0.0 | 13 |
| `base_model` berbeda di 13 entri itu (menurut metadata) | **13** (tidak ada pasangan base_model sama; gpt-5-2-high vs gpt-5-2-codex tercatat sebagai model berbeda) |
| `base_model` dengan trajektori **milik sendiri** | **12** (entri `gpt-5-2-codex` tidak memenuhi syarat, lihat temuan berikut) |
| Entri yang seluruh trajektorinya `mini_version` 2.1.0 | 11 (tanpa codex) + 1 duplikat (codex) ; gemini-3-pro campuran 2.1.0/2.2.2 |

G1 (≥ 8 model) **lolos** pada kedua cara hitung (13 atau 12).

**Temuan penting: trajektori entri `gpt-5-2-codex` identik byte-per-byte dengan `gpt-5-2-high`.**
- 500/500 file `.traj.json` punya SHA-256 yang sama dengan entri `gpt-5-2-high` (dicek dari `files.sha256`; tidak ada duplikasi hash lain antar entri v2).
- `model_name` di trajektori = `openai/gpt-5.2-2025-12-11`, bukan codex; rata-rata step trajektori (35,04) cocok dengan `instance_calls` `gpt-5-2-high` (35,046), bukan dengan metadata codex (28,072).
- Log evaluasi codex berbeda dari high (`patch.diff` berbeda di 459 dari 500 instance; `report.json` berbeda di 61), jadi patch yang dinilai di label codex tidak berasal dari trajektori yang tersimpan.
- Dugaan: salah salin saat submit. Ini dugaan, bukan fakta terverifikasi. Konsekuensi: trajektori codex tidak boleh dipakai sebagai agent terpisah untuk fitur berbasis trajektori. Label dan log milik codex tetap ada tetapi tidak cocok dengan trajektori.

---

## 5. Lisensi (G9, langkah 2) → `data/manifest/licenses.csv`

Hanya fakta yang tercatat; bukan kesimpulan hukum. Dicek 21 Okt 2026.

| Sumber | Bukti | Jenis lisensi |
|---|---|---|
| `SWE-bench/experiments` (metadata entri) | Tidak ada file LICENSE di root; GitHub API `/license` = 404 | **tidak dinyatakan** |
| S3 `swe-bench-submissions/bash-only/` (trajektori dan log 13 entri v2.0.0) | Tidak ada objek LICENSE (`bash-only/LICENSE` 404, `LICENSE` 403); listing root bucket AccessDenied; direktori entri di repo hanya berisi `metadata.yaml`, logo, `per_instance_details.json` | **tidak dinyatakan** |
| Repo submitter v2.4.2 (`SWE-bench/20260901_mini-v2.4.2_gemini-3-5-flash`) | Tidak ada file LICENSE (clone commit `2f6637a2`); API license = null | **tidak dinyatakan** |
| Entri v2.0.0 | Tidak ada repo submitter; artefak di S3 (baris kedua) | **tidak dinyatakan** |
| `SWE-bench/SWE-bench_Verified` (daftar task, dipakai untuk 500 id) | Kartu dataset tanpa field license | **tidak dinyatakan di kartu dataset** |
| `SWE-agent/mini-swe-agent` (kode scaffold) | `LICENSE.md` | MIT (kode, bukan data) |
| `SWE-bench/SWE-bench` (kode harness) | `LICENSE` | MIT (kode, bukan data) |

Catatan: isi trajektori memuat output model dari beberapa penyedia (OpenAI, Anthropic, Google, dll.) dan isi repo SWE-bench; syarat penyedia model tidak diperiksa.

---

## 6. Kesamaan konfigurasi (langkah 3) → `data/interim/config_diff.csv`

Dibandingkan: `messages[0]` (system prompt), `info.config.agent|model|environment` (44 leaf path) pada setiap trajektori, per entri (hash per leaf; "VARIES" bila berbeda antar-run dalam satu entri). Skrip: `scripts/scan_v2.py`, `scripts/config_compare.py`, `scripts/template_diff.py`.

| Bagian | 13 entri v2.0.0 | v2.4.2 vs mayoritas v2.0.0 |
|---|---|---|
| System prompt (`messages[0]`) dan `agent.system_template` | **identik** (hash sama) | **identik** |
| `agent.step_limit` (250), `cost_limit` (3.0) | identik | identik |
| `agent.instance_template` | identik di 12 entri; **`gemini-3-pro-high`: 8 dari 500 run berbeda** | **berbeda** |
| Perbedaan template (diff) | hanya penomoran daftar: baris "3. The system executes… 4. … 5. …" menjadi "2. … 3. … 4. …" (satu langkah dihapus dari penomoran) | sama persis dengan varian 2.2.2 di atas |
| `mini_version` | 2.1.0 di semua, kecuali 8 run gemini-3-pro (**2.2.2**: sympy-23824, 23950, 24066, 24213, 24443, 24539, 24562, 24661) | 2.4.2 |
| `environment.pull_timeout` | 300; 8 run gemini-3-pro yang sama: 120 | 120 |
| `agent.max_consecutive_format_errors`, `agent.wall_time_limit_seconds` | tidak ada | ada (3 dan 0) |
| `model.format_error_template` | identik | **berbeda** |
| `agent_type` | `minisweagent.run.benchmarks.swebench.ProgressTrackingAgent` | `minisweagent.run.benchmarks.utils.common.ProgressTrackingAgent` |
| `environment.env.BASH_ENV` | tidak ada | `/root/.bashrc` |
| `model_type` | `LitellmResponseModel` (OpenAI/Responses: gpt-5-mini, gpt-5-2-high, codex) dan `LitellmModel` (lainnya); berbeda per penyedia | |
| `model.model_kwargs.*`, `model_name`, `set_cache_control`, `extra_headers.anthropic-beta`, `litellm_model_registry` | berbeda per model/penyedia (diharapkan) | v2.4.2 memakai `api_base` ke endpoint kompatibel-LLaMA dan `custom_llm_provider=openai`, serta `litellm_model_registry` yang menunjuk path lokal milik submitter |

README entri v2.4.2 menyatakan memakai `swebench.yaml` bawaan mini "unchanged".

**Rekomendasi (belum dieksekusi, butuh persetujuan Anda):**
1. **Tetap pisahkan v2.4.2** dari v2.0.0: ada perbedaan config nyata (field baru, format-error template, kelas agent, endpoint model) selain penomoran template. Cakupannya juga hanya 441/500.
2. **Jangan membuang 8 run `gemini-3-pro` yang 2.2.2**. Perbedaannya hanya penomoran template dan `pull_timeout`; tandai kolom `mini_version` per run dan putuskan nanti. Efek pada perilaku agent tidak diukur.
3. **Keluarkan `gpt-5-2-codex` dari pool trajektori** (duplikat trajektori gpt-5-2-high); simpan label/log-nya hanya sebagai catatan.
4. Perbedaan `model_type`/`model_kwargs` antar-model memang bagian dari "agent"; tidak perlu digabung atau dipisah karena itu.

---

## 7. Unduhan, checksum, dan pindaian usage per call

### 7.1 Unduhan (langkah 4)

- Struktur: `data/raw/bash-only/<entri>/{trajs,logs,preds...}`; salinan asli, tidak diubah. Repo metadata `SWE-bench/experiments` di `data/raw/swe-bench-experiments/repo` (commit `40f164d5`, 2026-09-03). Daftar 500 task: `data/raw/swe-bench-verified` (HF commit `78f471bf`).
- Ukuran total S3 untuk 13 entri v2.0.0 sebelum unduh: **6,5 GB** (33.538 file; trajektori 5,5 GB; `job-output.json` 0,47 GB; `test_output.txt` 0,44 GB; `report.json` 63 MB). Repo v2.4.2: 253 MB.
- Semua 33.538 objek terunduh dan dicocokkan ukuran byte dengan listing. 68 file gagal sekali karena gangguan DNS lokal dan berhasil pada percobaan ulang.
- **Satu trajektori berukuran 1,75 GB**: `glm-5-high/sphinx-doc__sphinx-9320`. Unduhan satu koneksi terlalu lambat; saya ganti ke unduhan paralel per rentang byte (ukuran akhir cocok).
- Checksum: `data/manifest/files.sha256` memuat 38.750 file di `data/raw` (tanpa folder `.git` dari clone).
- Catatan metode: unduhan memakai skrip saya (`scripts/s3_download.py`), bukan `analysis.download_logs`; hasilnya listing S3 anonim yang sama.

### 7.2 Bentuk pesan per entri (langkah 5)

Kode: `src/adapters/minisweagent.py` (bentuk dideteksi dari isi pesan). Pindaian atas **semua** trajektori v2: 342.954 step pada 6.940 file yang terparsing (satu file tidak, lihat 7.3).

| Bentuk | Lokasi usage | Dipakai oleh |
|---|---|---|
| `responses` (objek OpenAI Responses, tanpa `role`) | `message.usage` (`input_tokens`, `output_tokens`, `*_details.cached_tokens`, `output_tokens_details.reasoning_tokens`) | gpt-5-mini, gpt-5-2-high, gpt-5-2-codex (duplikat) |
| `chat_litellm` (role assistant, LiteLLM; ada `thinking_blocks`) | `message.extra.response.usage` (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `cache_creation/read_input_tokens`, `completion_tokens_details.reasoning_tokens`) | claude-4-5-haiku/opus/sonnet, claude-4-6-opus, gemini-3-flash, gemini-3-pro |
| `chat_openrouter` (ada `reasoning`/`reasoning_details`, usage punya `cost`) | `message.extra.response.usage` (+ `cost`, `cost_details`) | deepseek-3-2, glm-5, kimi-k2-5, minimax-2-5 |
| `chat_other` | `message.extra.response.usage` | gemini-3-5-flash (v2.4.2) |

Hasil per entri (`data/interim/usage_entries.csv`, kolom lengkap di sana). Semua entri: 100% step punya `prompt_tokens`, `completion_tokens`, dan biaya per call (`extra.cost`); 0 step dengan token negatif atau nol; 0 NaN.

| Entri | #step | Cached tercatat | Cache creation | Reasoning tokens (field) | Reasoning > 0 | Run dengan step < `api_calls` | Selisih step−api_calls (min) | Run lolos cek kelengkapan |
|---|---|---|---|---|---|---|---|---|
| claude-4-5-haiku-high | 33.059 | 100% | 100% | 100% | 100% | 18 | −1 | 100% |
| claude-4-5-opus-high | 16.446 | 100% | 100% | 100% | 100% | 1 | −2 | 100% |
| claude-4-5-sonnet-high | 24.143 | 100% | 100% | 100% | 100% | 6 | −2 | 100% |
| claude-4-6-opus | 14.466 | 100% | 100% | **14,3%** | 14,3% | 0 | 0 | 100% |
| deepseek-3-2-high | 43.683 | 100% | 0% | 100% | 99,8% | **281** | −12 | 100% |
| gemini-3-flash-high | 28.054 | **69,3%** | 0% | 100% | 100% | 7 | −3 | 99,6% |
| glm-5-high | 37.961 (499 file) | 100% | 0% | 100% | 100% | 72 | −2 | 99,8% (1 file tidak terparsing) |
| gpt-5-2-high | 17.520 | 100% | 0% | 100% | 79,7% | 3 | −1 | 100% |
| gpt-5-mini | 10.054 | 100% | 0% | 100% | 34,6% | 112 | −4 | 100% |
| kimi-k2-5-high | 24.687 | 100% | 0% | 100% | 99,98% | **248** | −27 | 100% |
| minimax-2-5-high | 30.219 | 100% | 0% | 100% | 100% | 6 | −1 | 100% |
| gpt-5-2-codex (duplikat) | 17.520 | sama dengan gpt-5-2-high | | | | 3 | −1 | 100% |
| gemini-3-pro-high | 25.628 | **75,0%** | 0% | 99,9% | 99,9% | 13 | −1 | **98,2%** |
| gemini-3-5-flash (v2.4.2) | 19.514 | **81,4%** | 0% | 100% | 100% | 1 | −1 | 100% |

Catatan hasil:
- **Lokasi reasoning tokens** terpisah dan konsisten: `completion_tokens_details.reasoning_tokens` (chat) atau `output_tokens_details.reasoning_tokens` (Responses). Nilai 0 pada sebagian step adalah nilai tercatat (bukan hilang). Pada claude-4-6-opus field hanya ada di 14,3% step (mode adaptive thinking); selebihnya **tidak tercatat**.
- **Cached tokens tidak lengkap** untuk keluarga Gemini (69–81% step punya kunci cached). Step tanpa kunci ditandai hilang, tidak diisi 0.
- **Step vs `api_calls`:** jumlah step terparsing tidak pernah lebih besar dari `api_calls`; selisih terbesar −27 (kimi). Run yang terpengaruh banyak di deepseek (281) dan kimi (248). Penyebab tidak diketahui (hipotesis: panggilan gagal atau retry tidak membentuk pesan assistant).
- **Biaya:** jumlah `extra.cost` per step sama dengan `info.model_stats.instance_cost` pada semua run yang bisa dibandingkan (selisih relatif maksimum 0,0; 6.488 run). Itu konsistensi internal log, bukan validasi harga (D0.5 belum dikerjakan). v2.4.2 tidak punya `instance_cost` (0 run bisa dibandingkan).
- **Definisi kelengkapan (G4) yang saya pakai:** file terparsing, ≥ 1 step, ada pesan `exit`, dan jumlah observasi ≥ jumlah step − 1. Itu operasionalisasi saya; bukan definisi dari DATA_AUDIT. Run tidak lolos: gemini-3-pro 9 (semua `ServiceUnavailableError`), gemini-3-flash 2 (`ServiceUnavailableError` 1, `Timeout` 1).
- `exit_status`: sebagian besar `Submitted`; `LimitsExceeded` hingga 11 run per entri (gemini-3-pro 11, glm-5 10). Run di bawah 10 step: claude-4-6-opus 41, gpt-5-mini 15, gemini-3-pro 11, kimi 5, flash 4, lainnya ≤ 1 (belum ada keputusan dibuang/tidak).

### 7.3 Yang tidak terparsing

- `glm-5-high/sphinx-doc__sphinx-9320` (1,75 GB): `json.load` melebihi RAM mesin (±1–2,5 GB bebas), parsing streaming dengan `ijson` tidak selesai dalam batas 15 menit. Ditandai `skipped_large_file_1748575913B` di `usage_scan_runs.csv`, dihitung sebagai tidak terparsing, tidak diimputasi.
- Pemeriksaan kasar (bukan parse, `scripts/big_regex_count.py`): 52 kemunculan `prompt_tokens`/`completion_tokens`/`cached_tokens`/`reasoning_tokens`, tidak ada yang `null`. Konsisten dengan ±52 step berusage tetapi tidak diverifikasi.
- Label run ini ada (`report.json`: resolved = True).

---

## 8. Label (G3), cakupan (G2), resolve rate (G7) (langkah 6) → `data/interim/labels_entries.csv`, `labels_runs.csv`

Label = `resolved` dari `logs/<instance>/report.json` (laporan harness per instance) di-join lewat `instance_id` ke 500 id Verified. Duplikat `(agent, instance_id)`: **0** di semua entri. Instance di luar Verified: 0.

| Entri | Task bertrajektori | Cakupan | Label dari report.json | Tanpa report.json | Leaderboard % | Dihitung % (resolved/500) | Selisih (pp) |
|---|---|---|---|---|---|---|---|
| claude-4-5-haiku-high | 500 | 100% | 500 | 0 | 66,6 | 67,0 | +0,4 |
| claude-4-5-opus-high | 500 | 100% | 500 | 0 | 76,8 | 76,8 | 0,0 |
| claude-4-5-sonnet-high | 500 | 100% | 498 | **2** (django__django-13315, django__django-14376) | 71,4 | 71,2 (356 dari 498 run berlabel; lihat §14) | −0,2 |
| claude-4-6-opus | 500 | 100% | 500 | 0 | 75,6 | 75,6 | 0,0 |
| deepseek-3-2-high | 500 | 100% | 500 | 0 | 70,0 | 70,0 | 0,0 |
| gemini-3-flash-high | 500 | 100% | 500 | 0 | 75,8 | 75,8 | 0,0 |
| glm-5-high | 500 | 100% | 500 | 0 | 72,8 | 72,8 | 0,0 |
| gpt-5-2-high | 500 | 100% | 500 | 0 | 72,8 | 72,8 | 0,0 |
| gpt-5-mini | 500 | 100% | 500 | 0 | 56,2 | 56,2 | 0,0 |
| kimi-k2-5-high | 500 | 100% | 500 | 0 | 70,8 | 70,8 | 0,0 |
| minimax-2-5-high | 500 | 100% | 500 | 0 | 75,8 | 75,8 | 0,0 |
| gpt-5-2-codex | 500 | 100% (trajektori duplikat) | 500 | 0 | 72,8 | 72,8 | 0,0 |
| gemini-3-pro-high | 500 | 100% | 500 | 0 | 69,6 | 70,6 | **+1,0** |
| gemini-3-5-flash (v2.4.2) | 441 | **88,2%** | 441 | 0 | 71,8 | 71,8 (359/500; 59 `no_generation` dihitung unresolved) | 0,0 |

Catatan:
- 2 run `claude-4-5-sonnet-high` tidak punya `report.json`; skrip memakai `per_instance_details.json` sebagai cadangan dan menandainya "bukan laporan harness". Menurut G3 ketat keduanya `label_missing`. **Terjawab di §14:** keduanya `label_missing` (fallback K5), resolved sonnet = 356 dari 498 run berlabel, sama dengan laporan sb-cli resmi. Angka 357 sebelumnya berasal dari label cadangan yang dilarang K6.
- `per_instance_details.json` **tidak boleh dipakai sebagai label**: pada `gemini-3-pro-high` semuanya `resolved: false` (353 konflik dengan `report.json`), dan pada `claude-4-5-haiku-high` ada 2 konflik (psf__requests-1921 dan -2317: report True, details False). File ini tidak ada untuk gpt-5-2-codex.
- Selisih `gemini-3-pro-high` +1,0 pp (353 resolved vs 348 menurut leaderboard); tepat di batas ≤ 1 pp. Penyebab tidak diketahui.

---

## 9. Status akhir kriteria G1–G10

Status final setelah task 01–07 (2 November 2026). Penilaian di bagian ini menggantikan penilaian awal 21 Oktober. Hitungan run dan step dari `data/interim/d0_08/key_numbers.csv` (`scripts/d0_08_key_numbers.py`).

| # | Kriteria | Ambang | Status | Bukti | Catatan |
|---|---|---|---|---|---|
| G1 | Agent dengan scaffold dan versi mayor sama | ≥ 8 model | **lolos** | §4, §6, K1; `data/manifest/sources.csv`, `data/interim/config_diff.csv` | 12 agent mini-SWE-agent v2.0.0, base model berbeda semua. `gpt-5-2-codex` dikeluarkan (K2). 8 run gemini-3-pro memakai 2.2.2, dipertahankan dengan flag `mini_version` (K7). v2.4.2 dipisah (K3) |
| G2 | Cakupan task per agent | ≥ 90% dari 500 | **lolos** (pool utama) | §8; `data/interim/labels_entries.csv`, `key_numbers.csv` | 12/12 agent 500/500 task. Pool aux v2.4.2: 441/500 (88,2%), gagal; tidak dipakai di pool utama |
| G3 | Label dari laporan harness resmi | 100% run berlabel, tanpa tebakan | **lolos dengan catatan** | §8, §14; `data/interim/label_overrides.csv`, `data/manifest/exclusions.csv` | 5.998/6.000 run berlabel dari `report.json`. 2 run sonnet (`django__django-13315`, `django__django-14376`) `label_missing`: tanpa `report.json`, Docker tidak terpasang, fallback K5. Tidak ada label tebakan; `per_instance_details.json` tidak dipakai (K6) |
| G4 | Run lengkap | ≥ 98% | **lolos** | §14, §17; `data/interim/quality_checks.csv`, `key_numbers.csv` | Definisi K9. 11 run tidak lengkap, semuanya run infra tanpa step (gemini-3-pro 9, gemini-3-flash 2). Terendah gemini-3-pro 491/500 = 98,2%. Run 1,75 GB terparsing (K4) |
| G5 | Token per step | 100% step punya `tokens_in`, `tokens_out`, `tokens_source` | **lolos** | §15, §16; `key_numbers.csv`, `tests/test_processed_invariants.py` | 305.972/305.972 step pool utama (dan 19.514/19.514 pool aux) punya token, `tokens_source = log` (K12). Token call FormatError tidak tercatat di log (K11), batas bawah biayanya di §16 |
| G6 | Validasi biaya | median selisih ≤ 5% per model | **lolos dengan catatan** | §16; `data/interim/d0_03/cost_check.csv`, `data/interim/price_fit.csv` | Diganti validasi USD dari `prices.csv` vs `cost_logged_usd` (tidak ada rekonstruksi token). 9/12 agent median 0,00%. deepseek 10,7%, kimi 33,4%, minimax 6,2%: selisih dari routing provider OpenRouter; per provider/endpoint 100% call tereproduksi tepat (K23). Pool aux tidak dinilai (tanpa harga, biaya log 0) |
| G7 | Resolve rate vs leaderboard | ≤ 1 pp | **lolos** | §8, §20; `data/interim/labels_entries.csv` | 11 agent selisih ≤ 0,4 pp. gemini-3-pro +1,0 pp, tepat di batas; penyebab tidak bisa dibuktikan (§14 masalah 4) |
| G8 | Tanpa kebocoran | semua cek §7.3 | **lolos dengan catatan** | §15, §17; `data/interim/leakage_checks.csv`, `data/interim/d0_04/leakage_summary.csv`, `tests/` | Level data: kolom terlarang tidak ada di `steps`/`step_text`/`tasks`, label hanya di `runs.parquet`. 61 run pool utama (18 instance) membaca riwayat git yang memuat baris gold/test (kandidat, belum ditandai). Kebocoran jaringan nyata hanya di pool aux (`psf__requests-6028`). Level fitur diuji ulang di E0 |
| G9 | Lisensi tercatat | 100% sumber | **lolos dengan catatan** | §5; `data/manifest/licenses.csv` | Lisensi tercatat untuk semua sumber. Repo `SWE-bench/experiments` tidak menyatakan lisensi; izin pakai data tidak dinyatakan. Rencana pemakaian di K20 (`USULAN`) |
| G10 | Run sukses di fold kalibrasi | ≥ 29 (0,90), ≥ 59 (0,95) | **lolos** | §18; `data/interim/calib_sizes.csv` | Pooling: ≥ 448 sukses di 72/72 fold (P1 12, P2 60), cukup untuk 0,95 dengan 3 sukses terhenti. Agent uji saja (`recal_pool`): 31–58 sukses, cukup 0,90, tidak cukup 0,95 |

---

## 10. Temuan audit awal (20–21 Oktober 2026)

Ringkasan final ada di §0. Daftar ini mencatat temuan audit awal yang paling berpengaruh, dengan status penyelesaiannya.

1. Trajektori `gpt-5-2-codex` identik dengan `gpt-5-2-high`; log evaluasinya milik patch lain. Entri dikeluarkan (K2). Pool utama 12 agent.
2. `per_instance_details.json` tidak bisa dipakai sebagai label (gemini-3-pro: semua false). Resolved sonnet = 356 dari 498 run berlabel (§14).
3. Usage per call (prompt, completion, cached/reasoning bila ada, biaya) tersedia di 100% step, tetapi bentuk pesan ada empat (`responses`, `chat_litellm`, `chat_openrouter`, `chat_other`); cached tokens hanya 69–81% pada keluarga Gemini (diisi 0 setelah dibuktikan, K14); reasoning tokens hanya 14% pada claude-4-6-opus.
4. Trajektori 1,75 GB (`glm-5-high/sphinx-doc__sphinx-9320`) **terparsing di task 01** dengan `TruncatingReader` (52 step); ukurannya berasal dari satu `extra.raw_output` (§14).
5. Step < `api_calls` = jumlah call FormatError yang pesan assistant-nya tidak disimpan; token dan biayanya tidak tercatat (§14, K11).
6. `gemini-3-pro-high`: 8 run memakai mini-SWE-agent 2.2.2 (template dan `pull_timeout` berbeda), dipertahankan dengan flag (K7).
7. Instance di v2.4.2 hanya 441 task.

---

## 11. Keputusan

Salinan status akhir dari `.agents/context/decisions.md` per 2 November 2026. `DIKONFIRMASI` = disetujui user. `USULAN` = dipakai sebagai default, **belum dikonfirmasi**, dan harus disetujui user atau pembimbing sebelum E0.

| # | Keputusan | Status | Hasil / catatan |
|---|---|---|---|
| K1 | Pool utama = 12 agent v2.0.0 (`pool = main`) | `DIKONFIRMASI` | 6.000 run |
| K2 | `gpt-5-2-codex` dikeluarkan (trajektori duplikat `gpt-5-2-high`) | `DIKONFIRMASI` | 1 baris `scope=entry` di `exclusions.csv` |
| K3 | v2.4.2 (`gemini-3-5-flash`) tidak masuk pool utama, `pool = aux_v2_4_2` | `DIKONFIRMASI` | 441 run, hanya untuk kemungkinan uji lintas versi |
| K4 | Run 1,75 GB: satu percobaan parsing terbatas, keluarkan kalau gagal | `DIKONFIRMASI` | terparsing (52 step), tidak dikeluarkan |
| K5 | 2 run sonnet tanpa `report.json` dinilai ulang dengan Docker; fallback `label_missing` | `DIKONFIRMASI` | Docker tidak terpasang → `label_missing`, tetap untuk Remaining-Cost Head |
| K6 | `per_instance_details.json` tidak pernah jadi sumber label | `DIKONFIRMASI` | |
| K7 | 8 run gemini-3-pro v2.2.2 dipertahankan dengan flag `mini_version` | `DIKONFIRMASI` | perbandingan di `eda.ipynb` |
| K8 | Run error infrastruktur `infra_error = true`, tidak dipakai Success Head | `DIKONFIRMASI` | 15 run (gemini-3-pro 11, gemini-3-flash 4) |
| K9 | Definisi kelengkapan run (G4) | `DIKONFIRMASI` | kolom `is_complete` |
| K10 | Run < 10 step dipertahankan | `DIKONFIRMASI` | 78 run |
| K11 | Step < `api_calls` tidak diperbaiki; tambah `n_format_errors` | `DIKONFIRMASI` (revisi diterima) | biaya FormatError hilang: kimi ≈ 4,4%, agent lain ≤ 2,1% |
| K12 | Token dari log, tanpa rekonstruksi; `tokenizers.json` tidak dibuat | `DIKONFIRMASI` | |
| K13 | `tokens_in` = seluruh input termasuk cache read/write | `DIKONFIRMASI` | terbukti tanpa normalisasi (§16) |
| K14 | Cached yang tidak tercatat diisi 0 hanya kalau terbukti | `DIKONFIRMASI` | diisi 0 untuk gemini-3-flash (8.618 step) dan gemini-3-pro (6.414 step); gemini-3-5-flash null |
| K15 | Satuan biaya: token utama, USD dengan/tanpa cache, `cost_logged_usd` untuk validasi | `DIKONFIRMASI` | |
| K16 | Teks dipisah ke `step_text/` dan dipotong; kolom observasi dari teks penuh | `DIKONFIRMASI` (D0 dan E0) | ditinjau ulang sebelum ablasi backbone neural |
| K17 | Kolom task terlarang tidak disalin; `difficulty` hanya EDA | `DIKONFIRMASI` | |
| K18 | Grup split = `agent_id` | **`USULAN`** | dipakai di `splits.parquet`; `P1_family` tidak dibuat |
| K19 | Parameter split (seed 20261102, GroupKFold(5) P2, fold kalibrasi 15% terstratifikasi per repo) | **`USULAN`** | undian kalibrasi dipakai bersama per task fold (belum dikonfirmasi) |
| K20 | Lisensi: riset internal, rilis hanya kode, daftar entri, `instance_id`, statistik agregat | **`USULAN`** | pertanyaan ke pengelola SWE-bench hanya oleh user |
| K21 | Prioritas kategori aksi `submit > edit > test > run > git > search > view > malformed > other` | `DIKONFIRMASI` | kategori `malformed` hanya muncul di glm-5-high |
| K22 | Teks reasoning provider tidak dipakai sebagai `thought_text` | `DIKONFIRMASI` | jumlah token reasoning tetap disimpan |
| K23 | USD dari harga resmi per model; `cost_logged_usd` = tagihan nyata | `DIKONFIRMASI` | G6 OpenRouter "lolos dengan catatan" |
| K24 | Tiga perbaikan klasifikasi dari pemeriksaan visual; task 02–05 dibangun ulang | `DIKONFIRMASI` | 971 step berubah kategori, 417 step `obs_status` ok → error (§19) |

**Usulan revisi yang masih terbuka** (dari bagian "Usulan revisi" `decisions.md`):
- `tokens_out` gemini-3-5-flash = completion + reasoning, supaya maknanya sama dengan pool utama. Sekarang tidak ditambah (K15 harfiah). Hanya pool aux.
- Flag `history_leak_candidate` per run untuk 61 run yang membaca riwayat git. Sekarang hanya dilaporkan (`leakage_checks.csv`).
- Parameter detektor penyimpangan (`configs/deviation_rules.yaml`) sementara sampai E8. Ini bukan nomor K, tetapi tercatat di §20.

Status keputusan pertanyaan audit awal (21 Oktober): codex → K2; gemini-3-pro 2.2.2 → K7; v2.4.2 → K3; lisensi → K20; run 1,75 GB → K4; definisi lengkap → K9; run < 10 step → K10; 2 run sonnet → K5.

---

## 12. Tidak diverifikasi / keterbatasan data

| Hal | Status |
|---|---|
| Data EarlyEval | tidak tersedia publik (§1); email ke penulis tidak dikirim (tidak ada kontak ke pihak luar) |
| Asal pool EarlyEval (apakah Bash Only) | dugaan; tidak ada pernyataan eksplisit |
| Supplementary paper / halaman ICSE, figshare | tidak diperiksa |
| Lisensi di luar fakta di §5 (syarat penyedia model, repo submitter tiap entri v0/v1) | tidak diperiksa; izin pakai pool utama tidak dinyatakan (K20 `USULAN`) |
| Label 2 run sonnet | `label_missing` (Docker tidak terpasang); tidak dinilai ulang |
| Penyebab selisih resolve rate gemini-3-pro +1,0 pp | bukti konsisten dengan rerun 8 run v2.2.2, tetapi tidak bisa dibuktikan (§14 masalah 4) |
| Harga per tanggal run (Februari 2026) | tidak diketahui; `prices.csv` memakai harga per tanggal pengambilan (2 November 2026) (§16) |
| USD agent OpenRouter vs tagihan nyata | berbeda karena routing provider (K23); tagihan nyata di `cost_logged_usd` (§16) |
| Biaya gemini-3-5-flash (pool aux) | tidak diketahui: tidak ada harga resmi, biaya log 0 |
| Token dan biaya call FormatError | tidak tercatat di log (K11); estimasi batas bawah karakter ÷ 4 tanpa tokenizer, hanya di laporan (§16) |
| Kurs JISDOR 30 Oktober 2026 (Rp 18.138,00) | dibaca lewat WebFetch; salinan sumber tidak tersimpan; verifikasi manual oleh user |
| Kebocoran lewat riwayat git (61 run) | commit yang dibuka bukan `base_commit`; apakah lebih tua dari base commit tidak bisa diverifikasi tanpa checkout repo (§17) |
| Baris gold/test yang terbaca lewat `file_read` | apakah sudah ada di repo pada base commit tidak diverifikasi (§17) |
| Kebocoran level fitur | belum diuji; diuji ulang saat modul fitur dibuat (E0) |
| Klasifikasi aksi/observasi | heuristik regex (`configs/`); diperiksa visual pada 483 baris dari 69 run, 3 pola diperbaiki (K24, §19); salah klasifikasi sisa tidak diukur di seluruh data. `other` tersisa ≤ 0,96% per agent |
| Teks observasi tersimpan | dipotong (2.000 awal + 4.000 akhir, K16); kolom turunan observasi dihitung dari teks penuh |
| Data pribadi/rahasia | config dipindai (0 temuan); teks tersimpan (`step_text`) dipindai dengan `configs/redaction.yaml`: 0 token rahasia, 90 path rumah (dari isi repo, bukan submitter) disamarkan di 77 baris (§17). Bagian observasi yang terpotong tidak disimpan, jadi tidak dipindai. Pola rahasia di luar regex itu tidak terdeteksi |
| Parameter detektor penyimpangan | sementara (`configs/deviation_rules.yaml`), direvisi di E8 |
| Undian fold kalibrasi bersama per task fold | dipakai, belum dikonfirmasi (K19 `USULAN`) |
| Entri v0.x dan v1.x | tidak diunduh/dipindai (di luar pool utama) |
| `job-output.json`, `test_output.txt`, `patch.diff` | terunduh dan di-checksum, tidak dianalisis |
| Temuan EDA | deskriptif; daya prediksi dari prefix adalah pertanyaan E0 (§20) |

---

## 13. File yang dihasilkan

- `data/manifest/sources.csv`, `licenses.csv`, `files.sha256`
- `data/interim/`: `s3_listing.csv`, `verified_ids.txt`, `usage_scan_runs.csv`, `usage_scan_steps.csv.gz`, `usage_entries.csv`, `config_leaves.json`, `config_diff.csv`, `labels_runs.csv`, `labels_entries.csv`
- Kode: `src/adapters/minisweagent.py`; `scripts/` (`s3_list.py`, `s3_download.py`, `s3_download_big.py`, `sha256_raw.py`, `scan_v2.py`, `summarize_usage.py`, `config_compare.py`, `template_diff.py`, `labels_v2.py`, `make_manifest.py`, `parse_big.py`, `big_regex_count.py`, `verified_ids.py`, `s3_sizes.py`)
- Semua Python dijalankan dengan `python -I` (venv di scratchpad: `huggingface_hub`, `pyyaml`, `pyarrow`, `pandas`, `ijson`). Seed tetap tidak relevan (tidak ada proses acak). Commit hash sumber: `SWE-bench/experiments` `40f164d5`, `20260901_mini-v2.4.2_gemini-3-5-flash` `2f6637a2`, `SWE-bench_Verified` `78f471bf`. Proyek ini bukan repositori git, jadi tidak ada commit hash kode.
- Usulan koreksi dokumen: `usulan_koreksi_dokumen.md`.
- File task 01–08 tercatat di bagian masing-masing (§14–§21). Output akhir D0: `data/manifest/` (`sources.csv`, `licenses.csv`, `files.sha256`, `exclusions.csv`); `data/processed/` (`runs.parquet`, `steps.parquet`, `step_text/`, `tasks.parquet`, `prices.csv`, `splits.parquet`); `notebooks/sanity_check.ipynb`, `notebooks/eda.ipynb`; `reports/figures/eda/`; checklist `.agents/checklists/d0-exit-gates.md`.

---

## 14. Penanganan masalah data (task 01)

Status per 2 November 2026. Skrip: `python -I scripts/d0_01_issue_checks.py`. Output: `data/interim/issue_checks.csv` (satu baris per masalah), bukti rinci di `data/interim/issue_checks/`, pemetaan exit status di `configs/exit_status.yaml`, pengecualian di `data/manifest/exclusions.csv`. Saat task 01 ditulis, keputusan K2, K4, K7, K9, K11, K13, K14 masih `USULAN`. Per task 02, semuanya (ditambah K5) berstatus `DIKONFIRMASI` di `.agents/context/decisions.md`.

| # | Masalah | Keputusan | Penanganan | Bukti | Status |
|---|---|---|---|---|---|
| 1 | `gpt-5-2-codex` duplikat `gpt-5-2-high` | K2 | Entri dikeluarkan (`scope=entry`) | 500/500 `.traj.json` SHA-256 identik; `patch.diff` beda di 459, `report.json` beda di 61 (`codex_vs_gpt52high_sha256.csv`) | excluded |
| 2 | `glm-5-high/sphinx-doc__sphinx-9320` 1,75 GB | K4 | Satu percobaan streaming `ijson` 3.6.0 (`yajl2_c`) dengan pemotong string, `scripts/d0_01_parse_big_stream.py` | Berhasil: 52 step = 52 `api_calls` = 52 blok usage (regex), biaya cocok dengan `instance_cost`, 3,7 s, RSS puncak 225 MB → `data/interim/big_run_sphinx-9320.parquet` | resolved |
| 3 | 2 run sonnet tanpa `report.json` | K5 | Fallback K5 (dipilih user, Docker tidak tersedia): `label_missing`, keluar dari Success Head, tetap untuk cost head | `exclusions.csv` (`affects=success_head`), `data/interim/label_overrides.csv`. Lihat catatan di bawah | excluded |
| 4 | 8 run gemini-3-pro v2.2.2, selisih +1,0 pp | K7 | Flag `mini_version` per run | 8 run = persis isi batch terakhir `exit_statuses_1771829747.*.yaml` (2026-02-23 06:55 UTC), semua `Submitted`; 5/8 resolved, sama dengan selisih 353 − 348 (`gemini3pro_v222_runs.csv`) | flagged |
| 5 | `per_instance_details.json` tidak andal | K6 | Tidak dipakai sebagai label | Kebijakan berlaku. Pengecualian yang masih ada: lihat masalah 3 | resolved |
| 6 | Cached tokens hilang di sebagian step Gemini | K14 | Dipindah ke task 03 | Belum diuji | flagged |
| 7 | Semantik `prompt_tokens` Anthropic via LiteLLM | K13 | Dipindah ke task 03 | Belum diverifikasi | unresolved |
| 8 | Step terparsing < `api_calls` | K11 | Tidak diperbaiki; `n_api_calls`, `api_calls_gap` dicatat | Lihat catatan di bawah (`api_calls_gap_by_agent.csv`, `api_calls_gap_inspect.csv`) | flagged |
| 9 | Run gagal karena infrastruktur | K8 | `infra_error` dari `configs/exit_status.yaml` | gemini-3-flash-high 4 (3 `ServiceUnavailableError`, 1 `Timeout`), gemini-3-pro-high 11 (`ServiceUnavailableError`); agent lain 0 (`exit_status_counts.csv`) | flagged |
| 10 | Run < 10 step | K10 | Dipertahankan | claude-4-6-opus 41, gpt-5-mini 15, gemini-3-pro-high 11, kimi 5, gemini-3-flash 4, claude-4-5-opus 1, gpt-5-2-high 1 | flagged |

### Catatan per masalah

**Masalah 2 (file 1,75 GB).** Pindaian byte (`data/interim/big_run_sphinx-9320_prescan.csv`) menunjukkan hampir seluruh file (1.748.040.970 byte) adalah **satu string JSON**: `extra.raw_output` pesan tool ke-79. Isinya output mentah sebuah skrip uji yang terjebak di prompt interaktif (`* Please enter some text.` berulang, dengan kode warna ANSI) sampai perintah dihentikan dengan exception. Model hanya melihat `content` pesan itu, yang sudah dipotong mini-SWE-agent menjadi 13.439 karakter. `ijson` selalu membangun setiap nilai string secara utuh, jadi parsing biasa butuh > 2 GB RAM. Itu sebabnya percobaan sebelumnya gagal. Percobaan kali ini memakai pembaca byte (`TruncatingReader`) yang mengganti string > 4 MB dengan 64 KB awal + penanda `...[TRUNCATED_RAW_BYTES=n]...` + 64 KB akhir sebelum masuk `ijson`. String lain lolos tanpa perubahan: diuji di `tests/test_truncating_reader.py` dan identik dengan `json.load` pada 3 trajektori glm lain. Hanya satu string yang terpotong (`raw_output` itu), dan tidak ada `content` yang terpotong. Run lengkap menurut K9 (52 step, 63 observasi, ada pesan exit, `Submitted`). Tidak ada baris di `exclusions.csv`. Task 02 harus memakai reader yang sama untuk file ini dan tidak memakai `raw_output` sebagai observasi.

**Masalah 3 (sonnet).** Kedua run hanya punya `patch.diff` (dicek ulang). Laporan resmi `trajs/sb-cli-reports/swe-bench_verified__test__20260216_mini-v2.0.0_claude-4-5-sonnet.json` mencatat keduanya di `error_ids` (harness resmi juga gagal menilai), dengan `resolved_instances = 356`. Angka 357 di §8 dan `data-state.md` berasal dari `labels_runs.csv`, yang masih memberi label kedua run dari `per_instance_details.json` (13315 = True, 14376 = False) dengan `label_missing = False`. Ini melanggar K6. File interim tidak diubah di task 01; task 02 wajib mengabaikan label fallback itu. Docker tidak terpasang, dan user memilih fallback K5 (2 November 2026). Kedua run menjadi `label_missing`: dicatat di `exclusions.csv` dengan `affects=success_head`, dan `data/interim/label_overrides.csv` menimpa label fallback di `labels_runs.csv`. Task 02 wajib memakai file override ini saat join label. Resolved sonnet = 356 dari 498 run berlabel, sama dengan laporan sb-cli resmi. Penilaian ulang tidak dilakukan, sehingga label kedua run tetap tidak diketahui.

**Masalah 4 (gemini-3-pro).** Riwayat batch dari `exit_statuses_*.yaml`: 7 dari 8 run pernah gagal infrastruktur di batch sebelumnya (`ServiceUnavailableError`, `AuthenticationError`, `Timeout`); `sympy__sympy-24066` tercatat di batch pertama lalu dijalankan ulang. Batch terakhir berisi tepat 8 run ini, dengan mini-SWE-agent 2.2.2. Jumlah resolved di batch itu (5) tepat sama dengan selisih terhadap leaderboard (69,6% = 348). Hipotesis "8 run ini dijalankan ulang setelah angka leaderboard dihitung" **tidak bisa diuji** secara langsung: daftar resolved per instance versi leaderboard tidak tersedia (`per_instance_details.json` semuanya `false`), dan folder entri bertanggal 20260226, setelah batch terakhir. Buktinya konsisten dengan hipotesis, tetapi tidak membuktikannya.

**Masalah 8 (step < `api_calls`).** Pada 6.425 dari 6.441 run pool main + aux yang terparsing, selisih `api_calls − n_steps` sama persis dengan jumlah pesan `user` setelah prompt. Pada 10 run dengan gap terbesar (5 deepseek, 5 kimi) semua pesan itu ber-`extra.interrupt_type = FormatError` dengan isi `No tool calls found in the response`. Artinya: model merespons tanpa tool call, pesan assistant-nya **tidak disimpan** di trajektori, dan hanya pesan error format yang tersimpan. Pesan user tersebut tidak punya `extra.cost`, dan `instance_cost` sama dengan jumlah `extra.cost` step yang tersimpan. Apakah call FormatError ditagih provider dan berapa tokennya: **tidak diketahui**. Akibatnya token dan biaya per run untuk agent dengan banyak FormatError (kimi 902 call, deepseek 570, gpt-5-mini 117, glm 75) kemungkinan lebih rendah dari biaya sebenarnya. 15 run sisanya semuanya run infra (4 gemini-3-flash, 11 gemini-3-pro; gap = 1, call terakhir gagal). Usulan revisi K11 ditulis di `decisions.md`.

**Kelengkapan (K9).** Dihitung dari `usage_scan_runs.csv` (hasil adapter yang ada) dan dicek ulang dari raw pada 50 run acak (seed 20261102): 50/50 cocok (`completeness_raw_sample.csv`). Run tidak lengkap: gemini-3-pro-high 9, gemini-3-flash-high 2, glm-5-high 1 (file 1,75 GB). Agent lain 0.

**Exit status (K8).** Nilai yang muncul di trajektori final: `Submitted`, `LimitsExceeded` (kelas agent), `ServiceUnavailableError`, `Timeout` (kelas infra), dan `null` (hanya file 1,75 GB). `AuthenticationError` hanya muncul di file batch lama gemini-3-pro. v2.4.2: 441/441 `Submitted`.

### Keterbatasan task 01

- Langkah 3 (penilaian ulang Docker) tidak dijalankan karena Docker tidak terpasang; dipakai fallback K5. Label `django__django-13315` dan `django__django-14376` tidak diketahui.
- Masalah 6 dan 7 hanya dicatat di task 01; pengujiannya di task 03.
- Panjang `raw_output` yang terpotong di run sphinx-9320 dicatat dalam byte JSON ter-escape, bukan jumlah karakter hasil decode.
- Cek ulang SHA-256 data raw (`scripts/d0_01_verify_raw.py`): 51/51 cocok (50 file acak, seed 20261102, + file 1,75 GB) → `data/interim/issue_checks/raw_sha256_recheck.csv`.

### File task 01

- Skrip: `scripts/d0_01_issue_checks.py`, `scripts/d0_01_parse_big_stream.py`, `scripts/d0_01_verify_raw.py`; helper `src/manifest.py`; tes `tests/test_truncating_reader.py`.
- Config: `configs/exit_status.yaml`. Environment: `requirements.txt`, `requirements.lock.txt` (`.venv` Python 3.12.4).
- Output: `data/manifest/exclusions.csv` (3 baris), `data/interim/issue_checks.csv`, `data/interim/issue_checks/*.csv`, `data/interim/label_overrides.csv`, `data/interim/big_run_sphinx-9320{.parquet,_prescan.csv,_summary.json,_parse.log}`.

---

## 15. Tabel run, step, teks, dan task (task 02)

Status per 2 November 2026. Skrip: `python -I scripts/d0_02_build_steps.py --agent <id>` (satu agent per proses), lalu `python -I scripts/d0_02_merge.py`. Hasil per agent ada di `data/interim/{runs,steps,step_text}/agent_id=<id>/`, lalu digabung ke `data/processed/`. Saat task 02 ditulis, K1, K3, K12, dan K15 masih `USULAN`; per task 03 keempatnya `DIKONFIRMASI` di `decisions.md`.

### Ringkasan

| | Nilai |
|---|---|
| Run (`runs.parquet`) | 6.441 = 12 × 500 (`pool = main`) + 441 (`aux_v2_4_2`). `gpt-5-2-codex` tidak diproses (K2) |
| Step (`steps.parquet`) | 325.486. Per agent sama dengan `usage_entries.csv`, ditambah 52 step dari file 1,75 GB glm |
| Token per step vs `usage_scan_steps.csv.gz` | **0 selisih** di semua agent (prompt, completion, cached, cache read/creation, reasoning, `extra.cost`, `n_actions`, bentuk pesan). File 1,75 GB dicocokkan dengan `big_run_sphinx-9320.parquet` (task 01) |
| `api_calls − n_steps` = jumlah FormatError | 6.426 dari 6.441 run. 15 sisanya run infra (gap −1, FormatError 0), sama dengan task 01 |
| FormatError (`n_format_errors`) | kimi 902, deepseek 570, gpt-5-mini 117, glm 75, haiku 18, sonnet 7, minimax 6, gemini-3-flash 5, gpt-5-2-high 3, gemini-3-pro 2, opus-4-5 2, gemini-3-5-flash 1, opus-4-6 0 |
| Label | Resolved sama dengan `labels_entries.csv` untuk semua agent. Sonnet: 356 dari 498 berlabel (2 `label_missing`, K5) |
| `usable_for_success_head` | 5.983 (6.000 main − 2 `label_missing` − 15 infra) |
| `usable_for_cost_head` | 6.000 (semua run main) |
| Waktu dan memori | 126 s total untuk 13 agent berurutan (cache disk hangat). Uji pertama gpt-5-mini dari disk dingin: 10,3 s. RSS puncak 272 MB (glm, termasuk file 1,75 GB) |
| Ukuran `data/processed/` | `steps.parquet` 20 MB, `step_text/` 78 MB, `runs.parquet` 0,5 MB, `tasks.parquet` 0,5 MB |
| Tes | `python -m pytest tests -q`: 54 lolos (adapter per bentuk pesan, aturan, invarian data olahan) |

### Pilihan pemrosesan (dicatat sesuai task 02)

- **Observasi = `content`** pesan `tool` (chat). Bentuk `responses` tidak punya `content`; padanannya adalah field `output` pada `function_call_output`. `extra.raw_output` tidak dipakai di mana pun. Kalau satu step punya beberapa command, observasinya digabung dengan baris baru.
- **`obs_returncode`** = `extra.returncode`. Nilainya tersimpan sebagai int atau string, lalu dinormalisasi ke int. Kalau tidak ada, dibaca dari tag `<returncode>` di teks. Kalau ada beberapa command, dipakai kode bukan-nol pertama. Null di 2,0% step (step tanpa observasi, mis. submit terakhir).
- **`obs_status`** mengikuti urutan keputusan di `configs/obs_patterns.yaml`. Returncode adalah sinyal utama. `timeout` diambil dari `extra.exception_info` atau blok `<exception>` (`timed out after 60 seconds`). Regex hanya pelengkap kalau returncode tidak ada. Keterbatasan: `grep` tanpa hasil (keluar 1) ikut `error`.
- **FormatError** tidak dihitung sebagai step. Jumlah sejak step sebelumnya ada di `n_format_errors_before`. FormatError setelah step terakhir dicatat di `n_trailing_format_errors` (tingkat run).
- **Thought** hanya berisi teks yang terlihat: `content` untuk chat, item `message` untuk responses. Reasoning tersembunyi (`reasoning`, `reasoning_content`, `thinking_blocks`, `reasoning_details`) tidak disimpan. **Akibatnya `thought_len = 0` di sebagian besar step**: deepseek 99,9%, gemini-3-flash 100%, gemini-3-pro 97,5%, glm 96,3%, gpt-5-2-high 89,7%, haiku 86,8%, sonnet 83,0%, minimax 78,9%, kimi 76,9%, gpt-5-mini 68,8%, opus-4-6 60,9%, opus-4-5 53,1%, gemini-3-5-flash 10,9%. Fitur teks berbasis thought praktis hanya bisa memakai command dan observasi, kecuali reasoning yang tersimpan sebagai teks biasa diizinkan (keputusan terbuka).
- **`elapsed_ms`** = `extra.timestamp` pesan assistant − timestamp observasi sebelumnya; null untuk step 1. Ini nilai turunan, bukan field log langsung.
- **`tokens_in`** untuk sementara = `prompt_tokens` / `input_tokens`. `tokens_cached` = `cached_tokens`, atau `cache_read_input_tokens` kalau `cached_tokens` tidak ada. Field mentah disimpan (`raw_*`) untuk normalisasi K13 di task 03. `tokens_cached_missing`: gemini-3-flash 30,7%, gemini-3-pro 25,0%, gemini-3-5-flash 18,6%, agent lain 0. `tokens_reasoning_missing`: claude-4-6-opus 85,7%, gemini-3-pro 0,1%, agent lain 0.
- **`excluded`** = true hanya untuk baris `exclusions.csv` dengan `affects=all`; tidak ada yang berlaku untuk 6.441 run ini. Dua run sonnet (`affects=success_head`) punya `excluded = false` dan `exclusion_reason = label_missing_no_report_json (affects=success_head)`, dan tetap `usable_for_cost_head`.
- **Teks (K16)**: observasi > 6.000 karakter disimpan sebagai 2.000 karakter awal + 4.000 karakter akhir (`obs_truncated = true`). Untuk observasi ≤ 6.000 karakter, `obs_tail` berisi sisa setelah 2.000 karakter awal, jadi `obs_head + obs_tail` = teks penuh. Kolom turunan observasi dihitung dari teks penuh. `redacted = false` (redaksi di task 04).
- **`tasks.parquet`** berisi `instance_id`, `repo`, `problem_statement`, `hints_text`, `created_at`, `version`, `difficulty` (K17). `eval_script`, `image`, dan kolom lain tidak disalin.

### Kategori aksi (`data/interim/category_coverage.csv`)

Fraksi command `other` di bawah 1,4% untuk semua 13 agent (gpt-5-mini 0,0%; tertinggi kimi 1,34%; glm 0,83%). Setelah K24 (§19): tertinggi kimi 0,96%, glm 0,50%. Target < 10% terpenuhi. 20 command `other` teratas per agent: `data/interim/category_other_top.csv`.

**Kategori `malformed` (disetujui user, 2 November 2026).** Sebelum kategori ini ada, `other` glm-5-high = 14,0%. Penyebabnya bukan celah aturan: argumen `command` berisi potongan array atau objek JSON, mis. `["astropy.utils._compiler"]`, lalu bash menjalankannya dan hasilnya `command not found`. Aturannya: command yang diawali `[` atau `{` dengan isi mirip JSON. Tes bash `[ -f x ]` dan `[[ -d x ]]` tidak ikut. Kategori ini menang atas aturan lain untuk command itu, karena kata seperti `cat` di dalamnya hanya data. Di tingkat step, prioritasnya tepat di atas `other`. Hasilnya, 5.237 command `malformed` di 5.224 step dan 151 run, **semuanya glm-5-high**; 5.216 step punya `action_category = malformed`. Agent lain: 0.

Urutan prioritas: `submit > edit > test > run > git > search > view > malformed > other`. Kategori `git` ditempatkan di antara `run` dan `search` karena `schema.md` belum memuatnya (usulan konfirmasi di `decisions.md`). Jumlah command submit kimi (735) dan minimax (557) melebihi jumlah run: sebagian run memanggil submit lebih dari sekali. `after_final_submit` = true hanya di 1 step (minimax).

### `test_result` (step yang berisi command test)

Null di 2,5–12,4% step test per agent (output dipotong mini-SWE-agent, dipotong `| head`, atau command `--help`). Porsi `error` tinggi (9–94%) karena runner sering gagal start. Dua penyebab terbanyak: pytest tidak terpasang (`pytest: command not found`, dominan di gpt-5-mini) dan `tests/runtests.py` gagal mengimpor Django. Aturan lengkap ada di `configs/obs_patterns.yaml`.

### Ukuran teks (`data/interim/text_size.csv`)

Total observasi penuh 356,1 juta karakter; yang disimpan 323,8 juta. Fraksi observasi yang terpotong 2–5% per agent, kecuali gpt-5-mini 19,8% (10.708 dari 319.102 observasi di semua agent). Thought terpotong di 2 step dan action di 196 step. Menyimpan observasi penuh hanya menambah sekitar 10% karakter.

### Keterbatasan task 02

- Label `django__django-13315` dan `django__django-14376` tetap tidak diketahui (fallback K5).
- Token dan biaya call FormatError tidak tercatat (K11). Normalisasi `tokens_in` dan pengisian cached yang hilang ditentukan di task 03 (K13, K14).
- `obs_status`, `error_type`, `test_result`, dan kategori aksi adalah heuristik regex. Pengujiannya terbatas pada contoh di `tests/test_step_rules.py` dan sampel acak yang saya periksa manual; tidak ada anotasi berlabel.
- Teks belum dipindai untuk rahasia (task 04).

### File task 02

- Kode: `src/adapters/minisweagent.py` (diperluas: `iter_steps`, `open_trajectory`, `RunStats`), `src/step_rules.py`, `scripts/d0_02_build_steps.py`, `scripts/d0_02_merge.py`.
- Config: `configs/action_categories.yaml`, `configs/obs_patterns.yaml`.
- Tes: `tests/test_adapter_forms.py`, `tests/test_step_rules.py`, `tests/test_processed_invariants.py`.
- Output: `data/processed/{runs,steps,tasks}.parquet`, `data/processed/step_text/`, `data/interim/category_coverage.csv`, `category_other_top.csv`, `text_size.csv`, `data/interim/d0_02/` (ringkasan per agent dan log).

---

## 16. Semantik token, harga, dan biaya USD (task 03)

Status per 2 November 2026. Bagian ini menggantikan isi "§5" yang disebut task 03 (nomor §5 sudah dipakai untuk lisensi). Urutan skrip (semua `python -I`):

1. `scripts/d0_03_scan_billing.py --agent <id>` (13 agent) → `data/interim/d0_03/billing_{steps,runs}/<id>.parquet`. Field billing yang tidak ada di `steps.parquet`: `total_tokens`, `usage.cost` dan `cost_details` OpenRouter, provider upstream, dan panjang pesan FormatError. Teks tidak disimpan.
2. `scripts/d0_03_price_fit.py` → `data/interim/price_fit.csv`, `data/interim/d0_03/token_semantics.csv`.
3. `scripts/d0_03_cost.py` → `data/processed/prices.csv`, kolom biaya di `steps.parquet` dan `runs.parquet`, `data/interim/d0_03/{k14_cached_check,cost_check,format_error_cost}.csv`.

Harga resmi ada di `configs/prices_official.yaml`. Salinan sumber yang bisa diunduh mentah (JSON OpenRouter, HTML harga Gemini) disimpan di `data/interim/d0_03/price_sources/`. Skrip ketiga idempoten: hash `steps.parquet` sama setelah dijalankan dua kali. Kalau `d0_02_merge.py` dijalankan ulang, `d0_03_cost.py` juga harus dijalankan ulang.

### Semantik `tokens_in` per bentuk pesan (K13, masalah 7)

| Bentuk | Agent | `tokens_in` = | Bukti |
|---|---|---|---|
| `chat_litellm` (Anthropic) | 4 claude | `prompt_tokens`, sudah **termasuk** `cache_read_input_tokens` dan `cache_creation_input_tokens` (H1) | Dengan harga resmi, H1 mereproduksi `cost_logged_usd` dengan residual relatif < 1e-6 di 100% step. H2 (prompt = input tanpa cache) menghasilkan biaya 4,8–5,8× lebih tinggi (median). NNLS di bawah H1: harga persis sama dengan harga resmi, R² = 1 |
| `chat_litellm` (Gemini) | gemini-3-flash, gemini-3-pro | `prompt_tokens`, termasuk `cached_tokens` | NNLS persis sama dengan harga (resmi atau tier), residual 0 |
| `responses` | gpt-5-2-high, gpt-5-mini | `input_tokens`, termasuk `cached_tokens` | NNLS persis sama dengan harga resmi, residual 0 |
| `chat_openrouter` | deepseek, glm, kimi, minimax | `prompt_tokens`, termasuk `cached_tokens` | Per provider/endpoint upstream, NNLS mereproduksi biaya dengan residual 0 di 100% call (R² = 1) |
| `chat_other` | gemini-3-5-flash (aux) | `prompt_tokens`; field cache tidak ada (`prompt_tokens_details = null`) | Tidak bisa diuji: `extra.cost` = 0 di semua step |

Kesimpulan: `tokens_in` sudah bermakna "seluruh input termasuk cache" di semua bentuk. Normalisasi tidak diperlukan, dan nilai task 02 tidak berubah. `tokens_cached` = cache read. `tokens_cache_creation` hanya ada untuk Anthropic (cache write 5 menit, harga 1,25× input). Di semua bentuk, `tokens_in ≥ tokens_cached + tokens_cache_creation` pada 100% step.

**Reasoning (K15, langkah 5).** Di 12 agent pool utama, `total_tokens = prompt + completion` pada 100% step, jadi reasoning sudah termasuk dalam `tokens_out`, dan biaya cocok dengan `completion_tokens` × harga output. Karena itu `reasoning_billed_as_output = true`.
- claude-4-6-opus: reasoning tidak tercatat di 85,7% step, tetapi biaya tetap tepat (residual 0). `completion_tokens` di step itu konsisten.
- glm (2,2% step), kimi (1,6%), deepseek (0,01%), minimax (0,05%): `reasoning_tokens` > `completion_tokens`, padahal biaya per provider tepat dengan `completion_tokens`. Field `reasoning_tokens` OpenRouter tidak selalu konsisten; `tokens_out` tetap memakai `completion_tokens`.
- **gemini-3-5-flash (aux):** `total_tokens = prompt + completion + reasoning` di 100% step, jadi reasoning dilaporkan **di luar** `completion_tokens`, dan `tokens_out` saat ini tidak memuat reasoning. Biayanya tidak bisa diverifikasi. **Keputusan terbuka**, lihat `decisions.md` bagian Usulan revisi.

### Cached tokens Gemini yang hilang (K14, masalah 6) → `k14_cached_check.csv`

| Agent | Step tanpa field cached | Residual relatif < 1% dengan cached = 0 | Keputusan |
|---|---|---|---|
| gemini-3-flash-high | 8.618 (30,7%) | 100% step (maks 2,8e-16) | diisi 0, `tokens_cached_missing = false` |
| gemini-3-pro-high | 6.414 (25,0%) | 100% step (maks 2,7e-16) | diisi 0 |
| gemini-3-5-flash (aux) | 3.625 (18,6%) | tidak bisa diuji (`extra.cost` = 0) | tetap `null`, `tokens_cached_missing = true` |

Aturan yang diterapkan (K14): field cached yang tidak ada diisi 0 hanya untuk agent yang lolos uji di atas. Nilai dibangun ulang dari `raw_*` setiap kali skrip dijalankan. Setelah aturan ini, `tokens_cached_missing` hanya bernilai true untuk gemini-3-5-flash.

### Harga resmi vs tersirat (langkah 1–2) → `data/processed/prices.csv`, `data/interim/price_fit.csv`

Harga resmi diambil 2 November 2026, dalam USD per 1 juta token (input / cache read / cache write / output). Harga tersirat berasal dari NNLS tanpa intercept per agent. Step dengan cached hilang tidak ikut fit.

| Agent | Resmi | Tersirat | Selisih > 5% | R² | Residual rel. median / P90 |
|---|---|---|---|---|---|
| claude-4-5-haiku-high | 1 / 0,10 / 1,25 / 5 | sama persis | – | 1,000 | 0 / 0 |
| claude-4-5-opus-high | 5 / 0,50 / 6,25 / 25 | sama persis | – | 1,000 | 0 / 0 |
| claude-4-5-sonnet-high | 3 / 0,30 / 3,75 / 15 | sama persis | – | 1,000 | 0 / 0 |
| claude-4-6-opus | 5 / 0,50 / 6,25 / 25 | sama persis | – | 1,000 | 0 / 0 |
| gpt-5-2-high | 1,75 / 0,175 / – / 14 | sama persis | – | 1,000 | 0 / 0 |
| gpt-5-mini | 0,25 / 0,025 / – / 2 | sama persis | – | 1,000 | 0 / 0 |
| gemini-3-flash-high | 0,50 / 0,05 / – / 3 | sama persis | – | 1,000 | 0 / 0 |
| gemini-3-pro-high | tidak tercantum (preview) | prompt ≤ 200k: 2 / 0,20 / – / 12; > 200k (7 step): 4 / 0,40 / – / 18 | – | 1,000 per tier | 0 / 0 |
| gemini-3-5-flash | tidak tercantum (deprecated) | tidak ada (biaya log 0) | – | – | – |
| deepseek-3-2-high | 0,26 / 0,13 / – / 0,38 | 0,261 / 0,150 / – / 0,378 | cache +15,5% | 0,992 | 0,16% / 0,54% |
| glm-5-high | 1,00 / 0,20 / – / 3,20 | 0,975 / 0,200 / – / 3,181 | – | 0,977 | 0,37% / 2,5% |
| kimi-k2-5-high | 0,50 / 0,15 / – / 2,50 | 0,496 / 0,097 / – / 2,692 | cache −35,6%, output +7,7% | 0,970 | 5,6% / 11,7% |
| minimax-2-5-high | 0,27 / 0,03 / – / 0,95 | 0,328 / 0,033 / – / 1,230 | input +21,6%, cache +10,0%, output +29,5% | 0,874 | 8,7% / 9,6% |

- Harga tersirat gemini-3-pro sama dengan harga resmi penerusnya, gemini-3.1-pro-preview. Di `prices.csv` model ini punya dua baris tier (`min_prompt_tokens` 0 dan 200.001) dengan `implied_from_logs = true`.
- **Penyebab selisih di OpenRouter:** biaya per call adalah harga provider upstream yang melayani call itu (`usage.cost` = `extra.cost` di 100% step, tanpa BYOK). Provider berganti antar call: deepseek 3 provider (AtlasCloud 98%), glm 11, kimi 10, minimax 5. Per kombinasi agent × provider, NNLS tepat (residual 0) di 26 dari 29 kombinasi. Contoh: kimi Moonshot AI 0,60 / 0,10 / 3,00; Novita 0,57 / 0,095 / 2,85; AtlasCloud 0,50 / 0,089 / 2,60. Harga tingkat model OpenRouter hari ini juga berbeda dari harga provider saat run (Februari 2026). Contoh: cache read deepseek di AtlasCloud saat run 0,15, sedangkan harga model hari ini 0,13.
- Tiga provider yang di tingkat provider belum tepat ternyata terdiri dari beberapa endpoint atau periode harga. Setelah dipecah menurut tarif per call dari `cost_details` OpenRouter (`scope=endpoint:*` di `price_fit.csv`), semuanya tepat:
  - minimax "Minimax": 12.252 call di 0,30 / 0,03 / 1,20 dan 1.281 call tepat 2× (0,60 / 0,06 / 2,40, harga `minimax/highspeed`);
  - glm AtlasCloud: 1.184 call di 0,95 / 0,19 / 3,15 dan 587 call di 0,80 / 0,16 / 2,56;
  - glm SiliconFlow: seluruh `tokens_in` ditagih tarif datar tanpa diskon cache, yaitu 0,30 (326 call) dan 0,75 (92 call), dengan output 2,55. Ini juga menegaskan bahwa `tokens_in` adalah total input termasuk cache.

**Regresi per provider untuk deepseek, kimi, minimax (diminta setelah titik henti 1).** Setiap baris adalah fit NNLS di dalam satu agent. Nilai R² = 1,000 dan residual relatif median = P90 = 0 (≤ 8e-16) di semua baris.

| Agent | Provider / endpoint (n call) | Harga tersirat input / cache read / output |
|---|---|---|
| deepseek-3-2-high | AtlasCloud (42.947) | 0,26 / 0,15 / 0,38 |
| | SiliconFlow (637) | 0,27 / 0,27 / 0,42 |
| | Google (99) | 0,56 / 0,56 / 1,68 |
| kimi-k2-5-high | Moonshot AI (7.343) | 0,60 / 0,10 / 3,00 |
| | Novita (7.229) | 0,57 / 0,095 / 2,85 |
| | AtlasCloud (7.082) | 0,50 / 0,089 / 2,60 |
| | SiliconFlow (875) | 0,23 / 0,23 / 3,00 |
| | Fireworks (771) | 0,60 / 0,10 / 3,00 |
| | DeepInfra (460) | 0,45 / – / 2,25 |
| | BaseTen (332) | 0,60 / – / 3,00 |
| | Inceptron (243) | 0,50 / 0,12 / 2,40 |
| | Venice (201) | 0,75 / – / 3,75 |
| | Parasail (151) | 0,60 / 0,60 / 2,80 |
| minimax-2-5-high | Minimax `minimax` (12.252) | 0,30 / 0,03 / 1,20 |
| | Minimax 2× (1.281) | 0,60 / 0,06 / 2,40 |
| | Novita (12.672) | 0,30 / 0,03 / 1,20 |
| | Fireworks (2.732) | 0,30 / 0,029 / 1,20 |
| | SiliconFlow (645) | 0,30 / 0,30 / 1,20 |
| | AtlasCloud (637) | 0,30 / 0,03 / 1,20 |

"–" = tidak ada call dengan cache read di provider itu. Kesimpulan: semantik token ketiga agent benar. Selisih USD terhadap log sepenuhnya berasal dari harga provider yang melayani tiap call, yang berbeda dari harga resmi tingkat model hari ini.

### Validasi biaya USD vs log (G6 versi data ini) → `cost_check.csv`

`cost_usd_cache` dihitung dari `prices.csv`, lalu dibandingkan dengan `cost_logged_usd` per step.

| Agent | Median \|USD − log\| / log (step) | Median per run | Total USD (cache) | Total log | Total tanpa cache | G6 (≤ 5%) |
|---|---|---|---|---|---|---|
| 4 claude, 2 gpt, 2 gemini v2.0 | 0,00% | 0,00% | sama dengan log | | | **lolos** |
| glm-5-high | 0,00% | 0,31% | 269,69 | 267,19 | 848,81 | **lolos** |
| deepseek-3-2-high | 10,66% | 7,12% | 207,45 | 223,92 | 311,32 | **lolos dengan catatan** (K23): selisih dari routing provider OpenRouter, bukan semantik token |
| kimi-k2-5-high | 33,39% | 23,11% | 93,45 | 73,28 | 235,75 | **lolos dengan catatan** (K23): sama; cache read resmi 0,15 vs efektif ~0,097 |
| minimax-2-5-high | 6,23% | 9,43% | 31,87 | 36,65 | 172,01 | **lolos dengan catatan** (K23): sama |
| gemini-3-5-flash (aux) | – | – | null | 0 | null | tidak dinilai (tanpa harga, tanpa biaya log) |

Pool utama: total biaya log **US$2.666,54**, USD dengan caching US$2.667,97, tanpa caching **US$9.962,73**.

**Kurs:** Rp 18.138,00 per USD, **JISDOR Bank Indonesia 30 Oktober 2026** (https://www.bi.go.id/id/statistik/informasi-kurs/jisdor/default.aspx). Harga diambil Senin 2 November 2026 pukul 08.20 WIB, saat JISDOR hari itu belum terbit, jadi dipakai hari kerja terakhir. Dengan kurs ini, biaya log pool utama ≈ Rp 48,37 juta, dan tanpa caching ≈ Rp 180,70 juta. Angka JISDOR dibaca dua kali lewat WebFetch dengan hasil sama. Unduhan HTML mentahnya diblokir, sehingga salinan sumber kurs tidak disimpan. **User akan memverifikasi angka ini secara manual.**

Invarian: `C_usd` step terakhir = 0, dan `c_usd + C_usd` = total run (toleransi 1e-9). Hal yang sama berlaku untuk versi tanpa cache. Kolom USD bernilai null hanya untuk gemini-3-5-flash (`tests/test_costs.py`).

### Biaya FormatError yang tidak tercatat (K11, langkah 6) → `format_error_cost.csv`

Estimasi ini **tidak** ditambahkan ke kolom biaya. Asumsinya:
- Input call gagal ke-j sebelum step t ≈ `tokens_in_t − (k − j + 1) × e`, dengan e = karakter pesan FormatError / 4 (perkiraan; tanpa tokenizer, K12).
- Harganya = tarif input efektif step t.
- Batas bawahnya = `tokens_in` step sebelumnya × harga cache read.
- Output call gagal tidak diketahui, jadi dihitung 0.
- FormatError setelah step terakhir: 0 di semua agent.

| Agent | Call FormatError | Estimasi USD | Batas bawah USD | Fraksi biaya hilang (estimasi / batas bawah) |
|---|---|---|---|---|
| kimi-k2-5-high | 902 | 4,31 | 2,65 | **4,41% / 2,76%** |
| gpt-5-mini | 117 | 0,50 | 0,056 | **2,09% / 0,24%** |
| claude-4-5-haiku-high | 18 | 1,01 | 0,095 | 0,61% / 0,06% |
| deepseek-3-2-high | 570 | 0,76 | 0,38 | 0,37% / 0,18% |
| claude-4-5-sonnet-high | 7 | 0,76 | 0,074 | 0,23% / 0,02% |
| glm-5-high | 75 | 0,44 | 0,098 | 0,16% / 0,04% |
| lainnya (opus, gemini, gpt-5-2, minimax) | 0–6 | ≤ 0,11 | | < 0,1% |

Fraksi dihitung terhadap `total_usd_cache + estimasi`. Untuk kimi, estimasi input yang hilang 17,8 juta token, atau 4,0% dari `tokens_in` tercatat (448 juta).

### Ringkasan task 03

- `tokens_in` sudah memuat cache di semua bentuk pesan. Claude H1 terbukti dengan residual 0, H2 ditolak. Reasoning termasuk `tokens_out` di 12 agent pool utama.
- K14: cached yang hilang diisi 0 untuk gemini-3-flash (8.618 step) dan gemini-3-pro (6.414 step), karena residual 0 di 100% step. gemini-3-5-flash tetap null.
- G6: 9 dari 12 agent pool utama lolos dengan median selisih 0,00%. deepseek (10,7%), kimi (33,4%), dan minimax (6,2%) **lolos dengan catatan** (K23): per provider/endpoint 100% call tepat, jadi selisihnya berasal dari routing OpenRouter dan perubahan harga, bukan semantik token.
- Biaya FormatError yang hilang: kimi ≈ 4,4% (batas bawah 2,8%), gpt-5-mini ≈ 2,1%, agent lain < 1%.
- Keputusan: harga untuk agent OpenRouter = harga resmi tingkat model (K23, `DIKONFIRMASI` 2 November 2026). Masih terbuka: `tokens_out` gemini-3-5-flash ditambah reasoning atau tidak (pool aux saja).
- Keterbatasan:
  - harga diambil per tanggal pengambilan (2 November 2026), bukan tanggal run (Februari 2026); halaman resmi hanya menampilkan harga hari ini;
  - estimasi token pesan FormatError memakai karakter ÷ 4 (tanpa tokenizer);
  - USD agent OpenRouter berbeda dari tagihan nyata karena routing provider (K23); tagihan nyata ada di `cost_logged_usd`;
  - biaya gemini-3-5-flash tidak diketahui;
  - angka JISDOR belum diverifikasi manual.
- K18–K20 masih `USULAN` dan tidak dipakai di task ini.

### File task 03

- Kode: `src/costs.py`, `scripts/d0_03_scan_billing.py`, `scripts/d0_03_price_fit.py`, `scripts/d0_03_cost.py`. Config: `configs/prices_official.yaml`. Tes: `tests/test_costs.py` (`python -m pytest tests -q`: 62 lolos).
- Output: `data/processed/prices.csv`; kolom `tokens_cached`, `tokens_cached_missing`, `cost_usd_cache`, `cost_usd_nocache`, `c_usd`, `C_usd`, `c_usd_nocache`, `C_usd_nocache` di `steps.parquet`; `total_tokens_cached`, `total_cost_usd_cache`, `total_cost_usd_nocache` di `runs.parquet`; `data/interim/price_fit.csv`; `data/interim/d0_03/`.

---

## 17. Kualitas, kebocoran, dan kebersihan isi (task 04)

Status per 2 November 2026. Bagian ini menggantikan "§7" yang disebut task 04, karena nomor §7 sudah dipakai untuk unduhan. Skrip (semua `python -I`):

- `scripts/d0_04_integrity.py` → `data/interim/quality_checks.csv`, `data/interim/d0_04/after_final_submit_by_agent.csv`
- `scripts/d0_04_leakage_scan.py` → `data/interim/leakage_checks.csv`, `data/interim/d0_04/leakage_summary.csv`
- `scripts/d0_04_redact.py` → `data/interim/redaction_stats.csv`

Tes: `tests/test_leakage.py`. Kontrak fitur: `docs/feature_contract.md`. Fungsi pemotong prefix: `src/prefix.py`.

### Integritas (§7.1) → `quality_checks.csv`

Ada 13 cek × 13 agent = 169 baris. Hasilnya **0 gagal**, 156 lolos, dan 13 `catatan`. Semua catatan sudah ditangani keputusan yang ada.

| Cek | Hasil |
|---|---|
| Duplikat `(agent_id, instance_id)`, `instance_id` di luar 500 id Verified, `parse_error` | 0 di semua agent |
| Token negatif, null, `tokens_in = 0`, `tokens_out = 0`, cached + cache write > `tokens_in`, `cost_logged_usd` negatif/null | 0 di semua agent |
| Run tanpa pesan assistant | gemini-3-flash 2, gemini-3-pro 9. Semuanya `infra_error` (K8): call pertama gagal, sehingga tidak ada step |
| Run tidak lengkap (K9) | gemini-3-flash 2, gemini-3-pro 9 (semuanya infra). glm-5-high 0 menurut `is_complete` di `runs.parquet` |
| Step vs `api_calls` | Selisih = `n_format_errors` di semua run, kecuali 15 run infra (call terakhir gagal). Total call yang hilang: kimi 902, deepseek 570, gpt-5-mini 117, glm 75, haiku 18, gemini-3-pro 13, gemini-3-flash 9, sonnet 7, minimax 6, gpt-5-2 3, opus-4-5 2, gemini-3-5-flash 1, opus-4-6 0 (K11) |
| `after_final_submit` | 1 step di 1 run (minimax). Run dengan lebih dari satu step submit: gemini-3-flash 5, deepseek 3, gpt-5-mini 2, haiku 1, minimax 1. Run tanpa step submit: gemini-3-pro 21, opus-4-6 8, opus-4-5 7, glm 10, lainnya ≤ 4 (`after_final_submit_by_agent.csv`) |

### Kebocoran (§7.3, G8) → `leakage_checks.csv`, `d0_04/leakage_summary.csv`

**Metode.** Untuk setiap task, diambil 3 baris tambahan (`+`) terpanjang dari `test_patch` dan 3 dari gold patch. Syaratnya: ≥ 30 karakter, bukan import, dan bukan komentar. Total 16.212 baris uji dan 10.932 baris gold diperiksa di pool utama. Baris itu dicari di **teks observasi penuh dari raw**, bukan hanya teks tersimpan, dan di command agent. Hit diklasifikasikan:
- `written_first`: agent menulis baris itu di command sebelum atau pada step observasi pertama;
- `obs_before_write`: baris muncul di observasi sebelum agent menulisnya;
- `act_only`: hanya muncul di command.

Command pada step hit pertama juga dikelompokkan: `git_history` (`git show/log/diff <rev>`), `network` (`curl`, `wget`, `git fetch`), `git_working_tree`, `file_read`, `other`. Baris disimpan sebagai sha1 + 60 karakter awal (data publik SWE-bench). Baris tidak disalin ke `data/processed/`.

**Pool utama (12 agent, 6.000 run):**

| | test_patch | gold patch |
|---|---|---|
| Hit total | 831 | 3.693 |
| `written_first` (agent menulis sendiri) | 67 | 1.707 |
| `act_only` | 210 | 27 |
| `obs_before_write` | 554 | 1.959 |
| … yang tidak ada di teks task | 498 | 1.660 |
| … lewat `file_read` (cat/sed/grep file repo) | 458 | 1.567 |
| … lewat `git_history` | 22 | 58 |
| … lewat `network` | 0 | 0 |

**Interpretasi.**
1. Hampir semua hit `obs_before_write` (92% untuk test_patch, 94% untuk gold) terjadi saat agent membaca file repo dengan `cat`, `sed`, atau `grep`. Pada sampel 12 hit acak (seed 20261102) yang saya periksa manual, semuanya baris yang **sudah ada di repo pada base commit**, misalnya assertion atau idiom uji yang sama di tes lain, atau kode yang dipindah. Ini bukan kebocoran. Karena repo tidak di-checkout (tanpa Docker), klaim ini tidak bisa diverifikasi untuk semua hit.
2. **Kandidat kebocoran lewat riwayat git:** 61 run di 18 instance pada pool utama (17 run untuk baris `test_patch`). Agent menjalankan `git show <commit>` atau `git diff <a>..<b>`, misalnya django-13279, pytest-5840, django-15315, sympy-13031. Commit yang dibuka **bukan** `base_commit`. Kemungkinan besar itu commit lampau: regresi yang di-revert oleh gold patch, atau commit yang menambah tes serupa. Apakah ada commit **masa depan** di image **tidak diketahui**, karena hubungan ancestry tidak bisa dicek tanpa repo dan tanpa jaringan.
3. **Pool aux (gemini-3-5-flash):** ada **kebocoran nyata lewat jaringan**. Di `psf__requests-6028`, agent menjalankan `curl` ke `github.com/psf/requests/pull/6028.patch` dan ke komentar issue-nya, lalu melihat patch resmi. Ada juga 6 run dengan `git_history`. Ini satu alasan tambahan bahwa entri v2.4.2 tidak dipakai di pool utama (K3).
4. 93% hit observasi juga ada di teks tersimpan (`obs_head + obs_tail`).

Tidak ada yang dihapus. Daftar run kandidat ada di `leakage_checks.csv` (`kind = obs_before_write`, `hit_cmd_class ∈ {git_history, network}`). Analisis yang sensitif terhadap kebocoran sebaiknya diulang tanpa run tersebut (`docs/feature_contract.md`).

**Cek level data (pytest `tests/test_leakage.py`):** `steps.parquet` dan `step_text/` tidak memuat kolom label, kolom SWE-bench terlarang, atau total run. `tasks.parquet` tidak memuat kolom terlarang. `after_final_submit` selalu berupa suffix run. `src/prefix.py` memotong prefix di submit terakhir. Hasil pindaian mencakup 13 agent.

**G8: lolos untuk level data; level fitur diuji ulang saat modul fitur dibuat.** Catatan: 61 run pool utama membaca riwayat git yang memuat baris gold/test (kandidat, tidak terverifikasi).

### Kebersihan isi (§7.4) → `redaction_stats.csv`

- Pola ada di `configs/redaction.yaml`: kunci Anthropic/OpenAI, AWS, token GitHub/HF/Slack, `Bearer`, kunci privat PEM, dan path rumah `/Users/<nama>/`, `/home/<nama>/`, `C:\Users\<nama>\`. Nama generik seperti `runner`, `user`, dan `ubuntu`, serta path container (`/testbed`, `/root`), tidak dicocokkan.
- **Token rahasia: 0 temuan** di semua agent.
- **Path rumah: 90 temuan di 77 baris** (glm 33, deepseek 10, lainnya 1–6 per agent). Nilainya berasal dari isi repo yang dibaca agent (`/home/djangoprojects` dari dokumentasi Django, `/home/pylint`, dan path fixture uji), bukan path submitter.
- Semua temuan diganti `<REDACTED:private_path>`, dan `redacted = true` di 77 baris.
- Redaksi diterapkan di `data/processed/step_text/` dan sumbernya `data/interim/step_text/`, supaya `d0_02_merge.py` tidak mengembalikan string asli. String asli tidak disimpan.
- Dua kali dijalankan, hasilnya sama (idempoten).
- `litellm_model_registry` entri v2.4.2 tidak tersalin ke `data/processed/`. Tidak ada kolom config di tabel olahan, jadi tidak ada yang perlu disamarkan.

### Ringkasan task 04

- Integritas: 0 cek gagal. 13 catatan: run infra tanpa step (11), selisih step vs `api_calls` = FormatError (K11), dan 1 step setelah submit (minimax).
- Kebocoran: 498 baris `test_patch` dan 1.660 baris gold muncul di observasi sebelum ditulis agent, sebagian besar dari file repo yang sudah ada (bukan bocor). Kandidat kebocoran lewat riwayat git ada di 61 run pool utama (18 instance). Kebocoran jaringan nyata hanya di pool aux (`psf__requests-6028`).
- G8: lolos untuk level data; level fitur diuji ulang saat modul fitur dibuat.
- Redaksi: 0 token rahasia, 90 path rumah di 77 baris.
- Keputusan terbuka: apakah 61 run kandidat riwayat git perlu ditandai (kolom flag) atau dikeluarkan dari evaluasi. Sekarang hanya dilaporkan.
- Tidak terverifikasi: apakah baris hit `file_read` sudah ada di repo pada base commit, dan apakah commit yang dibuka lewat `git show` lebih tua dari base commit (butuh checkout repo).
- `pytest`: 69 lolos.

---

## 18. Split dan ukuran kalibrasi (task 05, G10)

Status per 2 November 2026. Bagian ini menggantikan "§8" yang disebut task 05. Skrip: `python -I scripts/d0_05_splits.py`. Output: `data/processed/splits.parquet` (432.000 baris, 72 fold) dan `data/interim/calib_sizes.csv`. Tes: `tests/test_splits.py`.

**Keputusan yang dipakai dan masih `USULAN`:** K18 (grup = `agent_id`) dan K19 (seed 20261102, GroupKFold(5), kalibrasi 15% per repo). Keduanya belum dikonfirmasi user.

### Aturan yang diterapkan

- Run: `pool == main` dan `excluded == false`, yaitu 6.000 run (12 agent × 500 task). Tujuh belas run dengan `usable_for_success_head = false` tetap diberi role: 15 `infra_error` (gemini-3-flash 4, gemini-3-pro 11) dan 2 `label_missing` (sonnet). Modelling yang memfilternya. Kolom `n_test_runs_usable` dan `n_calib_runs_usable` di `calib_sizes.csv` mencatat jumlahnya.
- **P1 (12 fold).** Satu undian 75 task kalibrasi (15% dari 500, terstratifikasi per repo dengan kuota largest remainder) dipakai bersama oleh semua fold P1, supaya hasil antar agent uji sebanding. Role per fold:
  - `test` = A × 425 task;
  - `calib` = 11 agent lain × 75 task;
  - `train` = 11 agent lain × 425 task;
  - `recal_pool` = A × 75 task.
- **P2 (60 fold).** `GroupKFold(5, shuffle=True, random_state=20261102)` pada `instance_id`, menghasilkan 100 task per task fold. Untuk tiap task fold t, satu undian 60 task kalibrasi (15% dari 400 task non-uji, per repo) dipakai bersama oleh 12 agent. Role per fold:
  - `test` = A × 100 task;
  - `calib` = 11 × 60;
  - `train` = 11 × 340;
  - `recal_pool` = A × 60;
  - `unused` = A × 340 dan 11 agent lain × 100 task uji.
- Undian kalibrasi memakai `np.random.default_rng([20261102, i])` (i = 0 untuk P1, 1..5 untuk task fold P2). Pilihan "satu undian kalibrasi per task fold, bukan per agent uji" adalah pilihan implementasi saya. Task 05 tidak menentukannya.
- Pytest memeriksa:
  - satu role per run per fold;
  - task `calib`/`recal_pool` disjoint dari task `test`;
  - P2: task `train` disjoint dari `test` dan dari `calib`;
  - agent uji tidak ada di `train`/`calib`;
  - setiap task ada di tepat satu task fold;
  - jumlah task kalibrasi 75/60, dengan stratifikasi per repo selisih ≤ 1 task.
- `P1_family` (opsional) tidak dibuat.

### Ringkasan ukuran split

| Skema | Fold | train | calib | test | recal_pool | unused |
|---|---|---|---|---|---|---|
| P1 | 12 | 4.675 per fold | 825 | 425 | 75 | 0 |
| P2 | 60 | 3.740 per fold | 660 | 100 | 60 | 1.440 |

### Tabel G10 → `data/interim/calib_sizes.csv`

Hitungan run sukses hanya mencakup `label = true` dan `usable_for_success_head`.

| Skema | Run sukses di `calib` (pooling) min / median / maks | Sukses minimum satu agent training | Sukses agent uji di `recal_pool` min / median / maks |
|---|---|---|---|
| P1 (12 fold) | 594 / 596,5 / 605 | 47 (gpt-5-mini; 52 saat gpt-5-mini menjadi agent uji) | 47 / 55,5 / 58 |
| P2 (60 fold) | 448 / 460 / 503 | 31–41 | 31 / 43 / 50 |

| Kriteria (pooling) | Ambang | Fold P1 lolos | Fold P2 lolos |
|---|---|---|---|
| 0,90, tanpa sukses terhenti | ≥ 29 | 12/12 | 60/60 |
| 0,90, dengan 1/2/3 sukses terhenti | ≥ 46 / 61 / 76 | 12/12 | 60/60 |
| 0,95, tanpa sukses terhenti | ≥ 59 | 12/12 | 60/60 |
| 0,95, dengan 1/2/3 sukses terhenti | ≥ 93 / 124 / 153 | 12/12 | 60/60 |

| Kriteria (agent uji saja, `recal_pool`) | Ambang | Fold P1 lolos | Fold P2 lolos |
|---|---|---|---|
| 0,90 | ≥ 29 | 12/12 (min 47) | 60/60 (min 31) |
| 0,95 | ≥ 59 | 0/12 (maks 58) | 0/60 (maks 50) |

**G10: lolos.** Pooling memberi ≥ 448 run sukses di setiap fold P1 dan P2, cukup untuk target 0,95 bahkan dengan 3 sukses terhenti (≥ 153). Kalibrasi memakai agent uji saja (`recal_pool`) cukup untuk 0,90 di semua fold, tetapi **tidak cukup untuk 0,95** di fold mana pun. Varian kalibrasi ulang 10/25/50 run (README §10.5) bisa diambil dari `recal_pool`, yang berisi 75 run (P1) atau 60 run (P2) per fold. Dengan 50 run, sukses yang tersedia lebih sedikit lagi, jadi target 0,95 untuk varian itu dilaporkan dengan interval lebar.

Agent dengan sukses paling sedikit di kalibrasi adalah gpt-5-mini (resolve rate 56,2%). Stratifikasi per agent saat pooling (README §10.5) memakai `min_per_agent_success` sebagai batas: 47 di P1, 31–41 di P2.

### Ringkasan task 05

- `splits.parquet`: 72 fold (P1 12, P2 60), 6.000 run per fold, satu role per run. Semua cek otomatis lolos.
- G10: pooling ≥ 448 run sukses di semua fold, cukup untuk 0,90 dan 0,95, termasuk dengan 3 sukses terhenti. `recal_pool` agent uji: 31–58 sukses, cukup untuk 0,90 dan tidak cukup untuk 0,95.
- 17 run tidak dipakai Success Head (15 infra, 2 `label_missing`) tetap punya role dan tercatat per fold.
- Keputusan terbuka: K18 dan K19 masih `USULAN`. Undian kalibrasi dipakai bersama per task fold, bukan per agent uji, dan ini belum dikonfirmasi. `P1_family` tidak dibuat.
- Tidak terverifikasi: tidak ada; semua angka dihitung dari `runs.parquet`.
- `pytest`: 76 lolos.

---

## 19. Notebook sanity check (task 06)

Status per 2 November 2026. Notebook: `notebooks/sanity_check.ipynb`, dijalankan dengan `jupyter nbconvert --to notebook --execute --inplace`, output tersimpan. Hasil: `data/interim/d0_06/sanity_results.csv`, `sanity_failures.csv`, `visual_check.csv`. Tes: `tests/test_sanity.py`.

### Sampel

- 69 run dari 13 agent (12 pool utama + `gemini-3-5-flash` aux), diundi dengan `np.random.default_rng([20261102, 6])`.
- Per agent: 1 sukses, 1 gagal, 3 acak.
- Tambahan eksplisit: satu run `infra_error` (`gemini-3-flash-high::django__django-15732`), satu run 7 step (`gpt-5-mini::django__django-14765`), satu run gemini v2.2.2 (`gemini-3-pro-high::sympy__sympy-24443`), dan satu run v2.4.2 (`gemini-3-5-flash::django__django-11206`).
- Total 3.427 step.

### Cek otomatis

Ada delapan cek per run. Pembacaan raw ditulis ulang di notebook, terpisah dari `extract_step` adapter.
1. Jumlah step.
2. Token per step (`tokens_in`, `tokens_out`, cached, cache creation, termasuk aturan K14).
3. Biaya per step.
4. `action_text` pada 5 step pertama dan 2 step terakhir, setelah redaksi.
5. Reproduksi `action_category`/`obs_status`/`test_result` dari aturan `configs/`.
6. Total biaya terhadap `info.model_stats.instance_cost`.
7. Label terhadap `report.json`.
8. Invarian `c + C`.

**Hasil: 69/69 run lolos semua cek, 0 kegagalan.**

### Pemeriksaan visual dan perbaikan K24

Kategori dan status pada 483 step (5 pertama dan 2 terakhir per run) diperiksa berdampingan dengan teks aksi dan observasi. Pemeriksaan pertama menemukan tiga pola salah klasifikasi:

| # | Pola | Dulu → seharusnya |
|---|---|---|
| 1 | python/pytest dengan path (`/usr/bin/python3.10 x.py`) | `other`/`view` → `run`/`test` |
| 2 | `\|python` di dalam pola grep (`grep -E "(py\|python)"`) | `run` → `search` |
| 3 | `command not found` di tengah pipeline (`rg ... \| head`), kode keluar 0 | `obs_status` `ok` → `error` |

Atas keputusan user, ketiganya diperbaiki (K24 di `decisions.md`). Saat memeriksa hasil perbaikan, ditemukan celah serupa yang ikut diperbaiki: `python bin/test` dan `python -m sympy.testing.runtests` kini `test`. Aturan ada di `configs/action_categories.yaml` (`pattern_arg_commands`, prefix path `(?:\S*/)?`), `configs/obs_patterns.yaml` (`error_in_output`), dan `src/step_rules.py`. Tes baru ada di `tests/test_step_rules.py`.

Task 02–05 lalu dibangun ulang: build per agent, merge, redaksi, `d0_03_price_fit`, `d0_03_cost`, `d0_04_integrity`, `d0_04_leakage_scan`, `d0_05_splits`. Selisih sebelum dan sesudah (`data/interim/d0_06/k24_diff.csv`, 325.486 step):

| Kolom | Step berubah | Rincian terbesar |
|---|---|---|
| `action_category` | 971 (0,30%) | `run`→`test` 366 (sympy `python bin/test`), `other`→`run` 359, `other`→`test` 92, `view`→`test` 76, `run`→`search` 39, `view`→`run` 14 |
| `obs_status` | 417 (0,13%) | `ok`→`error` (gpt-5-2-high 263); `error_type` 416 menjadi `command_not_found` |
| `test_result` | 468 | null → pass 276, error 133, fail 59 (step yang kini dikenali sebagai `test`) |
| `is_write` | 8 | `true`→`false` (pola grep `"(patch\|...)"` dulu terbaca sebagai command `patch`) |

Yang tidak berubah: token, biaya, sisa biaya, `runs.parquet`, `quality_checks.csv`, `leakage_checks.csv`, `calib_sizes.csv`, dan `splits.parquet`. Redaksi tetap 90 temuan. Fraksi command `other` turun di semua agent; tertinggi kini kimi 0,96% (sebelumnya 1,34%).

Notebook dijalankan ulang dengan aturan baru. Hasilnya tetap 69/69 run lolos semua cek. Baris contoh di tabel visual kini benar: baris 70 `search`, baris 390 `run`, baris 319/330/337/344 `error`.

Catatan untuk fitur: `edit` mencakup penulisan skrip reproduksi sementara (`cat > reproduce_issue.py << EOF ... python reproduce_issue.py`), bukan hanya perubahan kode repo. Ini terjadi karena prioritas `edit` di atas `run`. Catatan ini tidak diubah oleh K24.

### Ringkasan task 06

- Tabel olahan cocok dengan raw pada 69 run sampel (13 agent, 3.427 step). Semua 8 cek otomatis lolos, termasuk kasus infra, run pendek, v2.2.2, dan v2.4.2.
- Contoh run lengkap di notebook: `claude-4-5-sonnet-high::sphinx-doc__sphinx-8265` (gagal, 112 step, US$2,11).
- Pemeriksaan visual: 3 pola salah klasifikasi, diperbaiki lewat K24, lalu task 02–05 dibangun ulang. Hasilnya 971 kategori dan 417 status berubah. Angka biaya, label, split, dan kebocoran tidak berubah.
- Keputusan terbuka: tidak ada yang baru. K24 sudah dikonfirmasi.
- Tidak terverifikasi: aturan tetap heuristik regex, dan perbaikan hanya diuji pada pola yang ditemukan di sampel. Masih mungkin ada salah klasifikasi lain di luar 483 step yang diperiksa.
- `pytest`: 82 lolos.

---

## 20. EDA dan tabel distribusi DATA_AUDIT §7.2 (task 07)

Status per 2 November 2026. Notebook: `notebooks/eda.ipynb`. Dijalankan dari kernel bersih dengan `jupyter nbconvert --to notebook --execute --inplace`, waktu eksekusi sekitar 41 detik, output tersimpan. Gambar ada di `reports/figures/eda/` (12 file). Notebook hanya membaca `data/processed/`, ditambah `exclusions.csv`, angka leaderboard (`labels_entries.csv`), dan `calib_sizes.csv`. Bagian ini adalah tabel distribusi yang diminta DATA_AUDIT §7.2. Penomoran §7 di laporan ini dipakai untuk unduhan, jadi tabelnya ditaruh di sini.

### Tabel distribusi (pool utama, 6.000 run)

Resolve dihitung dari 500 run per agent, sama dengan definisi leaderboard. Kolom token = total `tokens_in + tokens_out` per run, hanya run berlabel (5.983 run).

| Agent | Run | Resolve (/500) | Leaderboard | Selisih (pp) | Median step | P90 step | Run < 10 step | Median token sukses (juta) | Median token gagal (juta) | P90 token sukses | P90 token gagal | Submitted | LimitsExceeded | ServiceUnavailable | Timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-4-5-haiku-high | 500 | 67,0% | 66,6% | +0,4 | 63 | 102 | 0 (0,0%) | 1,16 | 2,00 | 2,68 | 4,19 | 500 | 0 | 0 | 0 |
| claude-4-5-opus-high | 500 | 76,8% | 76,8% | +0,0 | 29 | 54 | 1 (0,2%) | 0,38 | 0,84 | 1,09 | 2,66 | 493 | 7 | 0 | 0 |
| claude-4-5-sonnet-high | 500 | 71,2% | 71,4% | -0,2 | 45 | 72 | 0 (0,0%) | 0,76 | 1,20 | 1,57 | 2,66 | 499 | 1 | 0 | 0 |
| claude-4-6-opus | 500 | 75,6% | 75,6% | +0,0 | 23 | 56 | 41 (8,2%) | 0,16 | 0,34 | 0,79 | 2,43 | 492 | 8 | 0 | 0 |
| deepseek-3-2-high | 500 | 70,0% | 70,0% | +0,0 | 83 | 127 | 0 (0,0%) | 1,65 | 2,63 | 3,60 | 6,00 | 499 | 1 | 0 | 0 |
| gemini-3-flash-high | 500 | 75,8% | 75,8% | +0,0 | 54 | 82 | 4 (0,8%) | 1,38 | 1,85 | 2,66 | 3,84 | 496 | 0 | 3 | 1 |
| gemini-3-pro-high | 500 | 70,6% | 69,6% | +1,0 | 48 | 81 | 11 (2,2%) | 1,05 | 1,50 | 2,79 | 4,49 | 478 | 11 | 11 | 0 |
| glm-5-high | 500 | 72,8% | 72,8% | +0,0 | 66 | 126 | 0 (0,0%) | 0,93 | 1,97 | 2,70 | 5,07 | 490 | 10 | 0 | 0 |
| gpt-5-2-high | 500 | 72,8% | 72,8% | +0,0 | 31 | 57 | 1 (0,2%) | 0,35 | 0,65 | 1,20 | 2,36 | 500 | 0 | 0 | 0 |
| gpt-5-mini | 500 | 56,2% | 56,2% | +0,0 | 18 | 31 | 15 (3,0%) | 0,15 | 0,26 | 0,40 | 0,71 | 500 | 0 | 0 | 0 |
| kimi-k2-5-high | 500 | 70,8% | 70,8% | +0,0 | 44 | 84 | 5 (1,0%) | 0,47 | 0,84 | 1,53 | 2,87 | 499 | 1 | 0 | 0 |
| minimax-2-5-high | 500 | 75,8% | 75,8% | +0,0 | 52 | 105 | 0 (0,0%) | 0,57 | 1,26 | 2,15 | 5,01 | 497 | 3 | 0 | 0 |

Fraksi run < 10 step di semua agent: 78 run (1,3%), resolve rate 0,905. Run tidak dibuang (K10). Ke-42 run `LimitsExceeded` semuanya gagal: 30 punya biaya tercatat ≥ US$3, 8 mencapai 250 step.

### Ringkasan task 07

- **Ruang penghematan:**
  - run gagal memakan 40,6% token dan 37,9% USD;
  - batas atas O-outcome (hentikan semua run gagal setelah step k) 40,4% token di k = 3, 39,2% di k = 10, 36,1% di k = 20.
- **Sinyal untuk value rule:**
  - sisa biaya C_k sangat miring (skew sekitar 3,2);
  - di dalam sel run yang mirip (k = 10, P(sukses) 0,59–0,79), rasio P90/P10 C_k 11–64×;
  - mean residual life turun di awal run, lalu naik setelah sekitar step 40–60;
  - run gagal punya sisa biaya sekitar 1,7× run sukses.
- **Skala biaya antar agent berbeda sampai 15×:**
  - biaya kumulatif berkorelasi dengan sisa biaya hanya di dalam agent (ρ hingga 0,51), tidak lintas agent (≈ 0);
  - normalisasi per agent wajib untuk P1.
- **Shortcut identitas task kuat:**
  - resolve rate task di 11 agent lain memberi AUROC median 0,949;
  - 202 task selalu sukses dan 52 selalu gagal;
  - P2 dan baseline identitas task perlu dilaporkan di E5.
- **Sinyal perilaku sederhana kecil:**
  - sudah edit, test, atau test lulus di k = 10 menaikkan P(sukses) 0,09–0,11;
  - detektor penyimpangan (`configs/deviation_rules.yaml`, parameter sementara) hampir tidak membedakan outcome, dan no-progress n = 10 terlalu longgar;
  - revisi di E8.
- **File baru:** `configs/deviation_rules.yaml`, `src/deviation.py` (dengan tes di `tests/test_step_rules.py`).
- **Keputusan terbuka:**
  - parameter detektor penyimpangan masih sementara;
  - usulan normalisasi biaya per agent untuk fitur adalah keputusan desain modelling, bukan D0.
- **Tidak terverifikasi:**
  - semua temuan deskriptif;
  - apakah sebaran C_k bisa diprediksi dari prefix adalah pertanyaan E0;
  - USD pool aux tidak bisa dihitung, karena harga resmi tidak ada dan biaya tercatat 0.

---

## 21. Finalisasi dan sumber angka (task 08)

Status per 2 November 2026. Task ini tidak mengubah data. Satu skrip baru, `scripts/d0_08_key_numbers.py`, menghitung angka kunci pool per agent dan per pool dari `runs.parquet` dan `steps.parquet` ke `data/interim/d0_08/key_numbers.csv`. Angka di §0 dan §9 diambil dari file itu.

### Sumber angka per bagian

| Bagian | Sumber |
|---|---|
| §0, §9 (hitungan run, step, label, token, biaya total) | `scripts/d0_08_key_numbers.py` → `data/interim/d0_08/key_numbers.csv` |
| §1–§2 (EarlyEval, inventaris) | halaman dan API yang dibaca 20 Oktober 2026 (tercantum di tabel §1–§2), `scripts/s3_list.py` → `data/interim/s3_listing.csv` |
| §4–§5 (entri, lisensi) | `scripts/make_manifest.py` → `data/manifest/sources.csv`, `licenses.csv` |
| §6 (config) | `scripts/config_compare.py`, `template_diff.py` → `data/interim/config_diff.csv`, `config_leaves.json` |
| §7 (unduhan, usage) | `scripts/sha256_raw.py`, `scan_v2.py`, `summarize_usage.py` → `data/manifest/files.sha256`, `data/interim/usage_*.csv` |
| §8 (label, cakupan, resolve rate) | `scripts/labels_v2.py` → `data/interim/labels_entries.csv`, `labels_runs.csv` |
| §14 (task 01) | `scripts/d0_01_*.py` → `data/interim/issue_checks/`, `issue_checks.csv`, `label_overrides.csv`, `big_run_sphinx-9320_*` |
| §15 (task 02) | `scripts/d0_02_build_steps.py`, `d0_02_merge.py` → `data/processed/`, `data/interim/category_coverage.csv`, `text_size.csv` |
| §16 (task 03) | `scripts/d0_03_*.py` → `data/processed/prices.csv`, `data/interim/price_fit.csv`, `data/interim/d0_03/` |
| §17 (task 04) | `scripts/d0_04_*.py` → `data/interim/quality_checks.csv`, `leakage_checks.csv`, `redaction_stats.csv`, `data/interim/d0_04/` |
| §18 (task 05) | `scripts/d0_05_splits.py` → `data/processed/splits.parquet`, `data/interim/calib_sizes.csv` |
| §19 (task 06) | `notebooks/sanity_check.ipynb` → `data/interim/d0_06/` |
| §20 (task 07) | `notebooks/eda.ipynb` → `reports/figures/eda/` |

### Ringkasan task 08

- `data_report.md` sekarang memuat ringkasan satu halaman (§0), status akhir G1–G10 dengan bukti (§9), salinan status K1–K24 (§11), dan daftar keterbatasan yang diperbarui (§12).
- Status gate: G1, G2, G4, G5, G7, G10 lolos; G3, G6, G8, G9 lolos dengan catatan. Tidak ada gate yang gagal untuk pool utama.
- `.agents/checklists/d0-exit-gates.md` terisi penuh. `usulan_koreksi_dokumen.md` ditambah koreksi dari task 01–07.
- Keputusan belum dikonfirmasi: K18, K19, K20 (`USULAN`), ditambah tiga usulan revisi terbuka (§11).
- Tidak terverifikasi: lihat §12. Tidak ada angka baru selain `key_numbers.csv`.
- `pytest`: 83 lolos.

### Revisi notebook (3 November 2026)

- Nama file notebook tanpa nomor: `notebooks/sanity_check.ipynb` dan `notebooks/eda.ipynb`. Rujukan di `CLAUDE.md`, `.agents/`, dan laporan ini sudah diganti.
- Kode di sel notebook memakai bahasa Inggris: komentar, teks `print`, nama kolom turunan, dan label gambar. Nilai `why` di `data/interim/d0_06/sanity_results.csv` ikut berubah (misalnya `explicit: infra_error`); `tests/test_sanity.py` disesuaikan.
- Teks markdown (Bahasa Indonesia) ditulis ulang supaya lebih langsung. Heading tidak lagi bernomor; rujukan antarbagian memakai nama bagian. Satu angka di temuan EDA bagian 2 dikoreksi: resolve rate sama persis dengan leaderboard di 9 dari 12 agent, bukan 10.
- Kedua notebook dijalankan ulang dari kernel bersih; angka tidak berubah.
