# Ringkasan fitur (task 01)

Dibuat 2026-11-15 dari `artifacts/features/base.parquet` dan `scripts/features_summary.py`.

## Jumlah fitur per grup

| Grup | Jumlah | Catatan |
|---|---|---|
| `beh_` | 58 | 4 kategorikal: `beh_last_cat`, `beh_last_obs_status`, `beh_last_error_type`, `beh_last_test_result` |
| `cost_` | 7 | log1p dan rasio dalam run (EK6) |
| `txt_` | 32 | SVD teks step k, fit per fold (EK7) |
| `task_` | 32 | SVD `problem_statement`, fit per fold (EK7) |
| **Total grup utama** | 129 | |

`base.parquet`: 305,971 baris, 5,989 run (pool main, `after_final_submit` dibuang).

## Fraksi null per fitur (top 20, `beh_`/`cost_`, semua baris)

| Fitur | Fraksi null |
|---|---|
| `beh_first_test_pass` | 0.8101 |
| `beh_since_test_pass` | 0.8101 |
| `beh_since_test` | 0.6537 |
| `beh_first_test` | 0.6537 |
| `beh_first_edit` | 0.2165 |
| `beh_since_edit` | 0.2165 |
| `beh_since_write` | 0.2165 |
| `beh_first_write` | 0.2165 |
| `beh_first_error` | 0.1336 |
| `beh_since_error` | 0.1336 |
| `cost_ctx_growth_mean3` | 0.0196 |
| `beh_last_rc_nonzero` | 0.0194 |
| `beh_k` | 0.0000 |
| `beh_n_test` | 0.0000 |
| `beh_frac_test` | 0.0000 |
| `beh_n_submit` | 0.0000 |
| `beh_frac_submit` | 0.0000 |
| `beh_frac_malformed` | 0.0000 |
| `beh_n_malformed` | 0.0000 |
| `beh_n_other` | 0.0000 |

Null di `beh_first_*`/`beh_since_*` berarti event belum terjadi sampai step k (disengaja). `cost_ctx_growth_mean3` null hanya di step 1 (`ctx_growth_tok` tidak ada di step 1). `beh_last_rc_nonzero` null kalau `obs_returncode` null.

## Sanity check: Spearman terhadap label, step k = 10, baris `train` fold `P1:gpt-5-mini`

Bukan hasil. 4,624 run (usable Success Head, punya step 10); resolve rate 0.726. Fitur kategorikal tidak diikutkan.

| # | Fitur | Spearman ρ | n |
|---|---|---|---|
| 1 | `beh_n_edit` | +0.109 | 4,624 |
| 2 | `beh_frac_edit` | +0.109 | 4,624 |
| 3 | `beh_n_write` | +0.109 | 4,624 |
| 4 | `beh_streak_no_write` | -0.106 | 4,624 |
| 5 | `beh_ratio_read_edit` | -0.106 | 4,624 |
| 6 | `beh_flag_no_progress` | -0.106 | 4,624 |
| 7 | `beh_ratio_edit_test` | +0.102 | 4,624 |
| 8 | `beh_action_len_mean` | +0.102 | 4,624 |
| 9 | `txt_svd_9` | +0.095 | 4,624 |
| 10 | `beh_since_test` | -0.086 | 221 |
