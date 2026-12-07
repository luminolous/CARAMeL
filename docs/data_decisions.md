> Salinan referensi keputusan data D0 (`CARAMeL-data-audit/.agents/context/decisions.md`, 14 November 2026). Jangan diedit di sini.

# Keputusan pengolahan data

Status:
- `USULAN`: default yang dipakai sampai user mengonfirmasi atau mengubahnya. Laporan harus menyebut bahwa keputusan ini belum dikonfirmasi.
- `DIKONFIRMASI`: sudah disetujui user.

Hanya user yang boleh mengubah status. Agent yang menemukan alasan untuk merevisi keputusan menulisnya di bagian "Usulan revisi" di akhir file ini.

---

## Pool dan entri

**K1. Pool utama = 12 agent v2.0.0.** `DIKONFIRMASI`
claude-4-5-haiku-high, claude-4-5-opus-high, claude-4-5-sonnet-high, claude-4-6-opus, deepseek-3-2-high, gemini-3-flash-high, glm-5-high, gpt-5-2-high, gpt-5-mini, kimi-k2-5-high, minimax-2-5-high, gemini-3-pro-high.
Nilai kolom `pool` = `main`.

**K2. `gpt-5-2-codex` dikeluarkan dari pool.** `DIKONFIRMASI`
Trajektorinya duplikat `gpt-5-2-high`, dan labelnya tidak berasal dari trajektori itu. Satu baris di `exclusions.csv` dengan `scope=entry`, `reason=duplicate_trajectories_of_gpt-5-2-high`. Nilai `pool` = `excluded`. Label dan log-nya tidak dipakai di mana pun.

**K3. Entri v2.4.2 (`gemini-3-5-flash`) tidak masuk pool utama.** `DIKONFIRMASI`
Config-nya berbeda (field baru, `format_error_template`, kelas agent, endpoint) dan cakupannya hanya 441 task (gagal G2). Tetap diproses ke `runs.parquet` dan `steps.parquet` dengan `pool = aux_v2_4_2` untuk kemungkinan uji lintas versi nanti. Tidak dipakai di training, kalibrasi, atau uji LOAO utama.

## Run bermasalah

**K4. Run `glm-5-high/sphinx-doc__sphinx-9320` (1,75 GB): satu percobaan terbatas, lalu dikeluarkan.** `DIKONFIRMASI`
Coba parsing streaming sekali (lihat task 01) dengan batas waktu 60 menit dan pengaman RAM. Kalau gagal, keluarkan dengan `reason=oversize_unparsed`. Run ini sukses, jadi pengaruhnya pada target berhenti (run gagal) sangat kecil; tetap dicatat sebagai keterbatasan.
**Hasil (task 01):** terparsing dengan `TruncatingReader` (52 step), tidak dikeluarkan. `raw_output` 1,75 GB dipotong; observasi memakai `content`.

**K5. Dua run sonnet tanpa `report.json` dinilai ulang dengan harness SWE-bench lokal (Docker).** `DIKONFIRMASI`
Run: `django__django-13315` dan `django__django-14376`. Prediksi dibangun dari `patch.diff` masing-masing. Harness lokal divalidasi dulu dengan menilai ulang 3 run lain dari entri yang sama yang punya `report.json`; hasilnya harus identik. Label hasil penilaian ulang diberi `label_source = regraded_local_harness`, dengan versi `swebench` tercatat. Kalau Docker gagal atau validasi tidak cocok, kedua run menjadi `label_missing`: tidak dipakai untuk Success Head, kalibrasi, dan evaluasi, tetapi tetap boleh untuk Remaining-Cost Head (`usable_for_cost_head = true`). Detail di task 01 langkah 3.
**Hasil (2 November 2026):** Docker tidak terpasang, user memilih fallback. Kedua run `label_missing` (`data/interim/label_overrides.csv`). Harness resmi (sb-cli) juga mencatat keduanya di `error_ids`. Resolved sonnet = 356 dari 498 run berlabel.

**K6. `per_instance_details.json` tidak pernah menjadi sumber label.** `DIKONFIRMASI` (sesuai G3 ketat)

**K7. Delapan run gemini-3-pro v2.2.2 dipertahankan dengan flag.** `DIKONFIRMASI`
Kolom `mini_version` per run. EDA menampilkan perbandingan delapan run itu dengan sisanya. Tidak dikeluarkan dari pool.

**K8. Run dengan error infrastruktur ditandai `infra_error = true`.** `DIKONFIRMASI`
Termasuk `exit_status` `ServiceUnavailableError`, `Timeout`, atau exit lain yang bukan keputusan agent (daftar lengkap ditentukan di task 01 dari nilai `exit_status` yang ada). Run ini tetap ada di `runs.parquet` dan `steps.parquet`, tetapi dikeluarkan dari training, kalibrasi, dan evaluasi Success Head (`usable_for_success_head = false`), karena berakhirnya run tidak mencerminkan perilaku agent. Jumlahnya dilaporkan per agent.

**K9. Definisi kelengkapan run (G4) dari audit dipakai.** `DIKONFIRMASI`
Lengkap = file terparsing, ≥ 1 step, ada pesan exit, dan jumlah observasi ≥ jumlah step − 1. Kolom `is_complete`.

**K10. Run < 10 step dipertahankan.** `DIKONFIRMASI`
Monitor runtime akan bertemu run pendek saat deployment. Membuangnya (seperti EarlyEval) membuat estimasi penghematan bias. Monitor tidak bisa menghentikannya karena warm-up, dan itu dilaporkan. Kolom `n_steps` cukup untuk filter jika nanti dibutuhkan.

**K11. Step < `api_calls` tidak diperbaiki.** `DIKONFIRMASI`
Selisihnya dicatat per run (`n_api_calls`, `api_calls_gap`). Total biaya per step tetap dari log.
**Revisi diterima (2 November 2026):** kolom `n_format_errors` (run) dan `n_format_errors_before` (step). Selisih step < `api_calls` = jumlah call FormatError; token dan biayanya tidak tercatat, batas bawahnya diestimasi di task 03 sebagai keterbatasan.

## Token dan biaya

**K12. Token per step diambil dari log (`tokens_source = "log"`), tanpa rekonstruksi.** `DIKONFIRMASI`
Tokenizer tidak dibutuhkan. `tokenizers.json` tidak dibuat; DATA_AUDIT §3 diusulkan dikoreksi di `usulan_koreksi_dokumen.md`.

**K13. `tokens_in` = seluruh input yang dikirim pada step itu, termasuk bagian yang dibaca dari cache dan yang ditulis ke cache.** `DIKONFIRMASI`
Normalisasi per bentuk pesan ditentukan di task 03 setelah semantik `prompt_tokens` Anthropic diverifikasi dengan biaya per call.
Metode verifikasi (regresi terhadap `cost_logged_usd`) dikonfirmasi; hasilnya ditetapkan di task 03.

**K14. Cached tokens yang tidak tercatat.** `DIKONFIRMASI`
Isi 0 hanya kalau task 03 membuktikan bahwa biaya per call step tersebut cocok dengan harga tanpa cache. Kalau tidak terbukti, biarkan `null` dan tandai `tokens_cached_missing = true`.
Metode verifikasi dikonfirmasi; hasilnya ditetapkan di task 03.

**K15. Satuan biaya.** `DIKONFIRMASI`
Utama: token (u = tokens_in + tokens_out). USD dihitung dari `prices.csv` dalam dua versi (dengan dan tanpa caching). Biaya tercatat di log (`extra.cost`) disimpan sebagai `cost_logged_usd` dan dipakai untuk validasi harga. Reasoning token dihitung sebagai bagian dari `tokens_out` kalau provider memasukkannya ke `completion_tokens` atau `output_tokens` (diverifikasi di task 03).

## Teks

**K16. Penyimpanan teks dipisah dan dipotong.** `DIKONFIRMASI` (untuk tahap D0 dan E0; ditinjau ulang sebelum ablasi backbone neural)
`steps.parquet` tidak berisi teks. Teks disimpan di `data/processed/step_text/` per agent. Aksi dan thought disimpan penuh sampai 8.000 karakter. Observasi disimpan 2.000 karakter awal + 4.000 karakter akhir (bagian akhir memuat error dan hasil test), plus `obs_len` penuh di `steps.parquet`. Teks task di `tasks.parquet`, terpisah dari teks trajektori.
Wajib: semua kolom yang diturunkan dari observasi (`obs_status`, `error_type`, `test_result`, `is_write`) dihitung dari teks **penuh** saat parsing, sebelum dipotong. Task 02 juga mencatat total karakter observasi per agent dan fraksi observasi yang terpotong, supaya biaya menyimpan teks penuh bisa diukur.

**K17. Kolom task yang dilarang.** `DIKONFIRMASI`
`patch`, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS` tidak disalin ke `data/processed/`. Kolom `difficulty` boleh disalin untuk EDA, tetapi diberi tanda di `schema.md` bahwa kolom ini bukan fitur.

## Split

**K18. Grup split = `agent_id` (setelah K2 setiap agent punya base model berbeda).** `DIKONFIRMASI` (disetujui pembimbing, 14 November 2026)
Split sensitivitas opsional: grup = keluarga model (`claude`, `gemini`, `gpt`, lainnya per vendor). Hanya dibuat kalau task 05 selesai lebih cepat.

**K19. Parameter split.** `DIKONFIRMASI` (disetujui pembimbing, 14 November 2026)
Seed 20261102. GroupKFold(5) pada `instance_id` untuk P2. Fold kalibrasi = 15% task dari task non-uji, diambil terstratifikasi per repo. Detail di task 05.

**K20. Lisensi (G9).** `DIKONFIRMASI` (disetujui pembimbing, 14 November 2026)
Data dipakai untuk riset internal. Yang dirilis hanya kode, daftar entri, daftar `instance_id`, dan statistik agregat. Raw data dan teks olahan tidak dirilis. Pertanyaan ke pengelola SWE-bench hanya dikirim oleh user, bukan agent.

## Kategori dan teks (tambahan setelah task 02)

**K21. Prioritas kategori aksi: `submit > edit > test > run > git > search > view > malformed > other`.** `DIKONFIRMASI` (2 November 2026)
`git` diletakkan di antara `run` dan `search`. Command submit tetap menang, jadi `git diff` di dalam submit terbaca sebagai `submit`. Sumber aturan: `configs/action_categories.yaml`.

**K22. Teks reasoning provider tidak dipakai sebagai `thought_text` dan tidak disimpan sebagai teks.** `DIKONFIRMASI` (2 November 2026)
Berlaku untuk `thinking_blocks`, `reasoning`, `reasoning_details`, dan field sejenis. Alasan: ketersediaannya tidak seragam antar provider sehingga menjadi shortcut identitas model, dan model untuk MedAgentBench tidak punya reasoning. Jumlah token reasoning tetap disimpan di `tokens_reasoning`. `thought_len = 0` pada step yang hanya berisi tool call adalah nilai yang benar.

## Biaya (tambahan setelah task 03)

**K23. USD dihitung dari harga resmi per model; `cost_logged_usd` menyimpan biaya tagihan nyata.** `DIKONFIRMASI` (2 November 2026)
`cost_usd_cache` dan `cost_usd_nocache` memakai satu harga resmi per model (`prices.csv`, diambil pada tanggal pengambilan). Untuk agent OpenRouter, ini berarti harga tingkat model, bukan harga provider upstream per call. Alasan: USD dipakai sebagai satuan standar untuk perilaku agent. Routing provider OpenRouter adalah noise yang tidak bisa diprediksi dari prefix dan tidak bisa direproduksi. Biaya tagihan nyata tetap di `cost_logged_usd`. Selisih karena routing dicatat sebagai keterbatasan. G6 untuk agent OpenRouter di atas ambang 5% = "lolos dengan catatan" kalau setiap call tereproduksi tepat oleh harga tersirat provider/endpoint yang melayaninya (bukti bahwa semantik token benar).

## Klasifikasi step (tambahan setelah task 06)

**K24. Tiga perbaikan klasifikasi dari pemeriksaan visual task 06 diterapkan, lalu task 02–05 dibangun ulang.** `DIKONFIRMASI` (2 November 2026)
Perbaikannya:
1. `python` atau `pytest` yang dipanggil dengan path (`/usr/bin/python3.10 x.py`) dikenali oleh aturan `run`, `test`, dan `edit`.
2. Pemisah segmen (`|`, `;`, `&`, `(`) di dalam string ber-kutip satu baris yang menjadi argumen grep/rg/ag/ack tidak dianggap pemisah segmen. Contoh: `grep -E "(py|python)"` tetap `search`.
3. Output dengan baris `bash: line N: X: command not found` membuat `obs_status = error`, walaupun kode keluar 0 (pipeline seperti `rg ... | head`).

Sumber aturan: `configs/action_categories.yaml`, `configs/obs_patterns.yaml`, `src/step_rules.py`. Alasan: user memilih menerapkan perbaikan, tidak hanya mencatatnya sebagai keterbatasan.

---

## Usulan revisi

(Agent menulis di sini: nomor keputusan, temuan, usulan, bukti. Jangan mengubah keputusan di atas.)

**K11 (task 01, 2026-11-02).** Temuan: selisih `api_calls − n_steps` = jumlah pesan `FormatError` ("No tool calls found in the response") pada 6.425/6.441 run; 15 sisanya run infra. Pesan assistant dari call itu tidak disimpan dan tidak punya `extra.cost`. Usulan: tambah kolom `n_format_errors` per run di `runs.parquet`, dan catat di keterbatasan bahwa token/biaya call FormatError tidak tercatat (tidak direkonstruksi). Bukti: `data/interim/issue_checks/api_calls_gap_by_agent.csv`, `api_calls_gap_inspect.csv`.

**Skema `action_category` (task 02, 2026-11-02).** Temuan: `schema.md` tidak memuat `git` dalam urutan prioritas, padahal task 02 meminta kategori `git`. Dipakai: `submit > edit > test > run > git > search > view > other` (`configs/action_categories.yaml`). Usulan: konfirmasi urutan ini.

**Command rusak glm-5-high (task 02, 2026-11-02).** Temuan: 5.227 step glm-5-high (151 run) punya argumen `command` berupa potongan array/objek JSON (mis. `["astropy.utils._compiler"]`), yang dijalankan bash dan berakhir `command not found`. Ini perilaku model, bukan celah aturan. Karena itu `other` glm = 14,0%, di atas target 10%; tanpa command ini 0,8%. Usulan: tambah kategori `malformed` (command diawali `[` atau `{`) supaya sinyal ini bisa jadi fitur, atau biarkan di `other`.
**Diterima user (2026-11-02), diterapkan:** kategori `malformed`, prioritas di atas `other`, eksklusif per command. Hasil: 5.237 command, 5.224 step, 151 run, hanya glm-5-high; `other` glm turun ke 0,83%. Bukti: `data/interim/category_coverage.csv`, `category_other_top.csv`.

**K13 hasil (task 03, 2026-11-02).** Temuan: `tokens_in` (= `prompt_tokens` / `input_tokens`) sudah memuat cache read dan cache write di semua bentuk pesan. Claude: H1 mereproduksi `cost_logged_usd` dengan residual 0 di 100% step memakai harga resmi; H2 menghasilkan biaya median 4,8–5,8x. Normalisasi tidak diperlukan. Bukti: `data/interim/price_fit.csv` (`scope=official_prices`), `data_report.md` §16.

**K14 hasil (task 03, 2026-11-02).** Diterapkan sesuai K14: cached yang tidak tercatat diisi 0 untuk gemini-3-flash-high (8.618 step) dan gemini-3-pro-high (6.414 step), karena biaya dengan cached = 0 cocok dengan log di 100% step (residual maks 3e-16). gemini-3-5-flash tetap null (biaya log 0, tidak bisa diuji). Bukti: `data/interim/d0_03/k14_cached_check.csv`.

**Harga agent OpenRouter (task 03, 2026-11-02). Perlu keputusan.** Temuan: biaya per call OpenRouter = harga provider upstream yang melayani call itu, dan provider berganti antar call (deepseek 3, glm 11, kimi 10, minimax 5 provider). Harga model OpenRouter hari ini juga berbeda dari harga saat run. Dengan harga resmi tingkat model, G6 gagal untuk deepseek (median 10,7%), kimi (33,4%), dan minimax (6,2%). Dengan harga per provider tersirat dari log, residualnya 0 di 26 dari 29 kombinasi agent x provider. Usulan pilihan: (a) tetap memakai harga resmi tingkat model (berlaku sekarang; G6 gagal untuk 3 agent dan dicatat); (b) memakai harga per provider dari log untuk `cost_usd_cache` (perlu kolom provider per step dan baris `prices.csv` per provider); (c) memakai harga tersirat tingkat agent. Bukti: `data/interim/price_fit.csv` (`scope=provider:*`), `data/interim/d0_03/cost_check.csv`.
**Diputuskan user (2026-11-02): pilihan (a), menjadi K23.** Pemeriksaan lanjutan: setelah provider dipecah per endpoint (tarif output per call dari `cost_details`), 100% call deepseek, glm, kimi, dan minimax tereproduksi tepat (R² = 1, P90 residual relatif ≤ 8e-16). Provider "Minimax" ternyata dua endpoint (`minimax` dan 2×-nya, `minimax/highspeed`), glm AtlasCloud dua periode harga, dan glm SiliconFlow menagih seluruh input dengan tarif datar tanpa diskon cache (dua periode harga).

**`tokens_out` gemini-3-5-flash (task 03, 2026-11-02). Perlu keputusan.** Temuan: di entri v2.4.2, `total_tokens = prompt + completion + reasoning` di 100% step, jadi reasoning dilaporkan di luar `completion_tokens`. Di 12 agent pool utama, reasoning sudah termasuk `completion_tokens`. K15 secara harfiah tidak menambahkan reasoning ke `tokens_out` kalau provider tidak memasukkannya ke `completion_tokens` (berlaku sekarang). Usulan: `tokens_out` = completion + reasoning untuk entri ini supaya maknanya sama dengan pool utama (Google menagih thinking sebagai output). Hanya berpengaruh pada pool aux. Bukti: `data/interim/d0_03/token_semantics.csv`.

**Run yang membaca riwayat git (task 04, 2026-11-02). Perlu keputusan (tidak mendesak).** Temuan: pada 61 run pool utama (18 instance), baris gold patch atau `test_patch` muncul di observasi dari `git show <commit>` / `git diff <a>..<b>` sebelum agent menulisnya sendiri. Commit yang dibuka bukan `base_commit`. Kemungkinan commit lampau, tetapi tidak bisa diverifikasi tanpa repo. Di pool aux, `gemini-3-5-flash::psf__requests-6028` mengunduh patch PR resmi lewat `curl` (kebocoran nyata). Usulan: tambah flag `history_leak_candidate` per run di `runs.parquet` untuk analisis sensitivitas di E0; jangan dikeluarkan dari training karena perilaku ini memang terlihat saat runtime. Saat ini hanya dilaporkan. Bukti: `data/interim/leakage_checks.csv` (`hit_cmd_class`), `data_report.md` §17.
