> Salinan referensi README repo D0 (14 November 2026). Untuk RQ, daftar eksperimen, dan jadwal, yang berlaku adalah `.agents/context/experiment-plan.md`.

# CARAMeL: Cost-Aware Runtime Abort Monitor for LLMs

**Judul penelitian (EN):** *CARAMeL: Cost-Aware Early Stopping for Runtime Monitoring of LLM Agents*  
**Judul penelitian (ID):** *CARAMeL: Cost-Aware Early Stopping untuk Runtime Monitoring LLM Agent Berbasis Sinyal Perilaku*

> **Nama:** CARAMeL adalah backronym dari **C**ost-**A**ware **R**untime **A**bort **M**onitor for **L**LMs. Karamel harus diangkat dari api pada momen yang tepat: terlalu cepat masih berupa gula cair, sedikit terlambat sudah gosong. Monitor ini memutuskan kapan sebuah run agent dihentikan sebelum compute terbuang.

> **Status:** draft rencana riset KP, **revisi 1 (20 Oktober 2026)** setelah feedback pembimbing. Belum ada eksperimen yang dijalankan; tahap berikutnya audit dan pre-processing data (lihat `DATA_AUDIT.md`).
> **Durasi:** ±3–4 bulan (±5 minggu sudah berjalan; sisa ±9–11 minggu).
> **Target output:** paper (arXiv / workshop) dan repo GitHub.

---

## Daftar Isi

1. [Ringkasan](#1-ringkasan)
2. [Latar Belakang](#2-latar-belakang)
3. [Rumusan Masalah](#3-rumusan-masalah)
4. [Tujuan](#4-tujuan)
5. [Batasan](#5-batasan)
6. [Dasar Teori](#6-dasar-teori)
7. [State of the Art](#7-state-of-the-art)
8. [Research Gap dan Posisi Penelitian](#8-research-gap-dan-posisi-penelitian)
9. [Kontribusi](#9-kontribusi)
10. [Metode: CARAMeL (Cost-Aware Dual-Head Monitor)](#10-metode-caramel-cost-aware-dual-head-monitor)
11. [Data dan Benchmark](#11-data-dan-benchmark)
12. [Protokol Eksperimen](#12-protokol-eksperimen)
13. [Risiko dan Mitigasi](#13-risiko-dan-mitigasi)
14. [Jadwal](#14-jadwal)
15. [Pemetaan ke Slide PPT](#15-pemetaan-ke-slide-ppt)
16. [Hal yang Harus Diverifikasi](#16-hal-yang-harus-diverifikasi)
17. [Referensi](#17-referensi)

---

## 1. Ringkasan

LLM agent sering menghabiskan compute pada run yang sudah pasti gagal. Metode early stopping yang ada (PrefixGuard, EarlyEval, Doomed from the Start) memutuskan berhenti hanya dari **P(gagal | prefix)**. Padahal nilai menghentikan sebuah run juga bergantung pada **sisa biaya** run itu: menghentikan run yang hampir selesai hanya menghemat sedikit token, sedangkan menghentikan run yang masih panjang menghemat banyak.

Penelitian ini mengusulkan **CARAMeL**, sebuah **Cost-Aware Dual-Head Monitor**: monitor black-box dengan dua head, yaitu **P(sukses)** dan **prediksi sisa biaya**, yang digabung dalam satu **aturan stopping berbasis nilai**. Target head sisa biaya tersedia gratis dari trajektori mana pun, berlabel atau tidak. Aturan ini dibandingkan dengan stopping berbasis threshold P(gagal) pada **success recall** yang sama, termasuk threshold pada classifier yang juga menerima prediksi sisa biaya sebagai fitur. Dengan begitu, gain dari *informasi* sisa biaya dipisahkan dari gain *aturan keputusannya*. Yang terakhir inilah klaim utama penelitian.

Aturan alarm berbasis biaya sudah dikenal di prescriptive process monitoring dan early classification of time series. Kebaruan CARAMeL dibatasi pada kombinasinya untuk LLM agent black-box: P(sukses) dari prediktor eksternal, prediksi sisa biaya token per prefix, dan kalibrasi success recall di level trajektori pada agent dan task yang tidak terlihat saat training.

Evaluasi utama memakai trajektori publik SWE-bench Verified dari satu scaffold (mini-SWE-agent, leaderboard Bash Only) dengan banyak model. Studi batas transfer memakai MedAgentBench (live, model lokal + API). Encoder neural dengan latent predictive pretraining (gaya JEPA) masuk sebagai ablasi backbone.

Dua komponen pendukung melengkapi monitor tanpa menjadi klaim kontribusi. **Analisis per jenis penyimpangan** (loop, error streak, no-progress) menunjukkan jenis run apa yang dihentikan dan seberapa dini. **Action Guard** memeriksa aksi tulis sebelum dieksekusi, karena keputusan stop di level trajektori baru aktif setelah monitor cukup yakin, sementara satu aksi destruktif bisa terjadi lebih dulu.

---

## 2. Latar Belakang

- LLM agent dipakai untuk tugas multi-step dengan akses tool: coding, terminal, rekam medis elektronik. Satu episode bisa mencapai puluhan sampai ratusan step dan ribuan token.
- Agent gagal dengan pola yang berulang: loop aksi yang sama, error beruntun, keluar dari tujuan, atau berhenti tanpa hasil yang valid. Kegagalan ini biasanya baru terdeteksi di akhir episode.
- Biaya yang terbuang besar. Satu pass evaluasi SWE-bench Verified dengan model frontier menghabiskan ratusan dolar (EarlyEval, Tabel I).
- Monitoring dengan **LLM-as-judge** per step mahal karena judge membaca ulang prefix yang terus memanjang.
- Monitoring **white-box** (probe hidden state, Doomed from the Start) mendeteksi kegagalan sangat dini, tapi tidak bisa dipakai pada model API.
- Monitoring **black-box ringan** (EarlyEval, PrefixGuard) murah dan bisa dipasang ke agent mana pun, tapi keputusan stop-nya hanya berbasis probabilitas outcome.
- Karya budget-aware (BAGEN, Budget Guard) menunjukkan bahwa estimasi sisa budget dari agent sendiri tidak andal, dan bahwa memasukkan interval sisa resource ke aturan stop tidak otomatis menambah penghematan pada task berbasis token (Budget Guard: 3–7%). Apakah informasi sisa biaya berguna untuk keputusan stop masih merupakan pertanyaan terbuka.

> **Catatan konteks angka:** penghematan 60,2% / 54,9% token (recall 90%) di Doomed berasal dari probe **hidden state** pada TextCraft/WebShop. Angka ini tidak boleh dipakai sebagai ekspektasi untuk monitor black-box tanpa keterangan.

---

## 3. Rumusan Masalah

**RQ1.** Pada success recall yang sama dan pada agent serta task yang tidak terlihat saat training, berapa penghematan biaya tambahan yang diberikan expected-value stop rule (p_k < τ · ĉ_k) dibanding threshold pada P(sukses), ketika kedua aturan menerima informasi sisa biaya yang sama (konfigurasi d vs b, §10.4)?

**RQ2.** Seberapa besar gain tersebut dibanding batas atas oracle (oracle cost, oracle outcome, keduanya), dan apakah gain bergantung pada backbone (LightGBM vs encoder neural dengan latent predictive pretraining)?

**RQ3.** Sejauh mana monitor yang dilatih di domain coding dapat ditransfer ke agent di domain medis, berapa recall empiris yang tercapai, dan berapa run berlabel yang dibutuhkan untuk kalibrasi ulang?

**Pertanyaan pendukung**

**RQ4.** Jenis penyimpangan apa (loop, error streak, no-progress) yang dihentikan monitor, dan seberapa dini relatif terhadap titik mulai penyimpangan?

**RQ5.** Seberapa efektif pemeriksaan precondition sebelum eksekusi (Action Guard) dalam memblokir aksi tulis berbahaya, dan berapa aksi tulis yang sah ikut terblokir?

RQ4 dan RQ5 menjelaskan *apa* yang dicegah monitor. Keduanya tidak mengubah klaim utama di RQ1–RQ2.

---

## 4. Tujuan

1. Menyusun dataset trajektori multi-model dari satu scaffold, lengkap dengan token dan biaya per step (direkonstruksi bila tidak tercatat), beserta laporan validasinya.
2. Merancang dan mengimplementasikan Cost-Aware Dual-Head Monitor yang backbone-agnostic.
3. Mengukur dekomposisi gain (a/b/c/d) pada target success recall 90% dan 95%, dalam satuan token dan USD.
4. Mengukur headroom metode dengan tiga varian oracle dan membandingkan backbone LightGBM vs encoder neural.
5. Mengukur batas transfer monitor dari SWE-bench ke MedAgentBench, termasuk kebutuhan label untuk kalibrasi ulang.
6. Menganalisis jenis penyimpangan yang dihentikan monitor beserta kedinian penghentiannya.
7. Mengevaluasi Action Guard sebagai lapisan pelengkap untuk aksi tulis destruktif di MedAgentBench.
8. Merilis kode, skema event, pipeline rekonstruksi biaya, dan hasil eksperimen sebagai repo GitHub.

---

## 5. Batasan

| Aspek | Batasan |
|---|---|
| Akses ke agent | Black-box: hanya aksi, observasi, dan metadata token. Tidak memakai hidden state |
| Fitur referensi | Tidak dipakai (gold patch tidak tersedia saat deployment) |
| Intervensi | Hanya STOP/continue (dan WARN untuk demo). Tidak ada repair otomatis |
| Benchmark | SWE-bench Verified (offline) dan MedAgentBench (live) |
| Data offline | Trajektori publik mini-SWE-agent (Bash Only). Reasoning token yang tidak tersimpan di log tidak bisa direkonstruksi dan dicatat sebagai keterbatasan |
| Satuan biaya | Token (utama) dan USD menurut tabel harga resmi per model pada tanggal yang disebutkan. Model lokal (Ollama) hanya dalam token |
| Kalibrasi | Success recall dilaporkan sebagai recall empiris + interval Clopper–Pearson. Tidak ada klaim jaminan, karena agent uji tidak exchangeable dengan agent kalibrasi |
| Model live | Ollama: qwen2.5-7B, llama3.1-8B; ditambah 1 model API |
| Compute | Laptop dengan RTX 4050 (6 GB VRAM) + Docker |
| Action Guard | Komponen pendukung berbasis aturan, dievaluasi pada 20–30 skenario uji di MedAgentBench; bukan kontribusi utama |
| OpenTelemetry | Opsional. Skema event dibuat kompatibel dengan span OTel, tapi instrumentasi OTel SDK tidak wajib karena referensi utama tidak memakainya |

---

## 6. Dasar Teori

**LLM agent dan ReAct loop.** Agent berulang kali menghasilkan pemikiran dan aksi, memanggil tool, lalu menerima observasi, sampai tugas selesai atau budget habis.

**Trajektori dan prefix.** Trajektori τ = (e₁, …, e_T), dengan e_k berisi aksi dan observasi di step k. Prefix τ₍:k₎ = (e₁, …, e_k) adalah semua yang terlihat sampai step k. Monitor runtime hanya boleh membaca prefix (kausal).

**Early outcome prediction.** Memprediksi outcome akhir y ∈ {0, 1} dari prefix. Data latih dibangun dengan memasangkan setiap prefix dengan label akhir trajektorinya (PrefixGuard, EarlyEval).

**Success recall.** Fraksi episode yang akhirnya sukses dan **tidak** dihentikan oleh monitor. Ini definisi recall di Doomed, berbeda dari recall deteksi kegagalan. Di setting runtime, menghentikan episode sukses berarti kehilangan output, sehingga success recall menjadi kendala utama.

**Optimal stopping berbasis nilai.** Keputusan lanjut/berhenti dibandingkan berdasarkan nilai harapan: manfaat yang diharapkan jika lanjut dikurangi biaya yang masih harus dikeluarkan.

**Alarm dan klasifikasi dini berbasis biaya.** Di prescriptive process monitoring, alarm pada kasus yang sedang berjalan dipicu dengan mempertimbangkan biaya intervensi dan biaya outcome buruk (Teinemaa dkk., 2018; Fahrenkrog-Petersen dkk., 2022). Di early classification of time series, keputusan menunggu atau memutuskan sekarang ditimbang dari biaya salah klasifikasi dan biaya keterlambatan (Achenchabe dkk., 2021). CARAMeL memakai prinsip yang sama di setting LLM agent.

**Gradient boosting (LightGBM) untuk target biaya.** Tree ensemble yang cepat di CPU (sub-milidetik per prediksi). Untuk target non-negatif dan miring kanan seperti sisa biaya, mean diprediksi dengan objektif Tweedie, atau dengan regresi pada log target yang hasilnya dikoreksi bias saat dikembalikan ke skala asli (smearing estimator). Regresi kuantil hanya dipakai untuk interval ketidakpastian.

**Kalibrasi dan Clopper–Pearson.** Threshold dipilih di data kalibrasi supaya fraksi run sukses yang tidak pernah dihentikan mencapai target. Interval Clopper–Pearson memberi batas bawah recall dari jumlah sampel yang terbatas. Jaminan sampel-hingga ala Doomed mengasumsikan exchangeability antara data kalibrasi dan data uji; pada protokol leave-one-agent-out asumsi ini tidak terpenuhi, sehingga yang dilaporkan adalah recall empiris beserta intervalnya.

**Latent predictive learning (gaya JEPA).** Encoder dilatih memprediksi representasi laten dari input berikutnya, bukan input mentah. Target laten berasal dari encoder target (EMA).

**Observability dan OpenTelemetry.** Setiap step direkam sebagai span terstruktur. Skema event proyek ini dibuat kompatibel dengan konsep span OTel; pemakaian OTel SDK bersifat opsional.

---

## 7. State of the Art

### 7.1 Enam referensi utama

| Paper | Metode inti | Benchmark | Kelebihan | Kelemahan |
|---|---|---|---|---|
| **PrefixGuard** (2605.06455) | Abstraksi step menjadi event diskrit, prefix-risk scorer (GRU/Transformer) dari terminal outcome | WebArena, τ²-Bench, SkillsBench, TerminalBench | Tanpa LLM saat inference, online, murah | Butuh label outcome dan training. Di beberapa benchmark (WebArena) alarm dini dengan false alarm rendah tidak tercapai |
| **AgentTether** (2607.06273) | Critical Transition Graph dari Transition Unit, HGT + anomaly detection, guidance repair | 261 task τ-bench, 3 domain | Lokalisasi penyebab dan perbaikan run | Bergantung pada LLM analyst/verifier (mahal, latensi). Intervensi berulang membuat agent re-plan |
| **When Evidence is Sparse** (2606.05414) | Prediktor berbasis attention untuk bukti kegagalan per-turn yang jarang, kebijakan α-STOP | BETOLD, P4G, AppWorld, ALFWorld, + 1 proprietary | Tidak mengasumsikan setiap turn adalah bukti. Satu kenop akurasi–kedinian | Tetap butuh model terlatih dan label trajektori |
| **Doomed from the Start** (2607.06503) | Linear probe pada hidden state, abort cascade dengan jaminan recall per round | TextCraft, WebShop × 3 model | Sinyal sejak round 1. Hemat 54,9–60,2% token pada recall 90% | Butuh akses white-box. Scorer berbasis perilaku nyaris chance di round 1 dan baru informatif di round 3–4 |
| **Failure-Aware Observability** (2606.01365) | Observability berbasis aturan untuk wasted computation pada multi-agent | GAIA (165 task validation) | Murah, interpretable, metrik "fraksi token setelah warning pertama" | Aturan handcrafted, cakupan terbatas untuk kegagalan semantik |
| **EarlyEval** (2609.02783) | Dua classifier LightGBM (sukses dan gagal) atas fitur behavioral + TF-IDF + referensi, Platt calibration, dual threshold | SWE-bench Verified (16 LLM, 7.805 trajektori), TerminalBench, Toolathlon | Sub-milidetik per step. Hemat 26% step dan 32,7% input token di SWE-bench (threshold 0,95). Protokol leave-one-agent-out | Untuk **evaluasi**, bukan runtime: ikut menghentikan run sukses. Aturan stop hanya threshold probabilitas. Tidak memodelkan sisa biaya |

**Temuan EarlyEval yang memengaruhi desain ini:**
- Failure-only pada threshold 0,95 di SWE-bench Verified: precision 96,7%, coverage 14,4%, step −15,4% (dengan fitur referensi).
- Fitur behavioral adalah pendorong utama. Tanpa fitur behavioral, coverage turun dari 34,8% ke 23,4%. Tanpa fitur tekstual, hampir tidak berubah.
- Backbone: MLP dan logistic regression kalah dari LightGBM di semua sumbu. Qwen-0.5B LoRA judge kompetitif dalam fidelity tapi hanya menghemat 17,9% step dan mahal per step.
- Scaffold yang tidak terlihat saat training lebih merusak performa daripada model yang tidak terlihat.

### 7.2 Budget-aware agent dan stopping berbasis biaya

| Paper | Metode inti | Temuan relevan | Beda dengan CARAMeL |
|---|---|---|---|
| **BAGEN** (2606.00198) | Budget awareness sebagai *progressive interval estimation*: di setiap step, agent memprediksi batas atas dan bawah sisa budget dan memberi alert bila tugas kemungkinan tidak selesai. Dievaluasi dengan rollout-replay pada Sokoban, Search-R1, SWE-bench, dan Warehouse; estimator Qwen-7B dilatih dengan SFT+RL | Model frontier cenderung terlalu optimistis. Early stop menghemat 28–64% token pada trajektori gagal. Coverage interval maksimal 47% setelah SFT+RL | Estimator berbasis LLM (agent sendiri atau Qwen-7B), bukan prediktor eksternal ringan. Penghematan dihitung pada run gagal, tanpa kendala success recall terkalibrasi pada agent yang tidak terlihat |
| **Budget Guard** (NeurIPS 2026 Workshop, *Who Verifies the Agents?*) | Wrapper CPU-only dengan dua bagian: interval sisa resource yang dikalibrasi conformal prediction, dan feasibility gate yang memutuskan stop | Interval coverage >85% pada 18 dari 19 kombinasi agent–task. Gate memangkas biaya per run sukses di Warehouse (\$1,61M → \$0,87M), tapi hanya 3–7% pada task token. Memasukkan interval ke aturan stop membuat gate lebih konservatif | Paling dekat dengan CARAMeL. Gate berbasis feasibility terhadap budget, bukan expected value yang mengalikan P(sukses) eksternal dengan sisa biaya. CARAMeL tidak mengasumsikan budget tetap dan dikalibrasi terhadap success recall pada agent yang tidak terlihat. *Perlu dikonfirmasi dari versi lengkap.* |
| **Alarm-based prescriptive process monitoring** (Teinemaa dkk., 2018; Fahrenkrog-Petersen dkk., 2022) | Prediktor outcome kasus bisnis yang sedang berjalan + threshold alarm yang dioptimalkan dengan cost model (biaya intervensi, biaya outcome buruk, efektivitas intervensi) | Konsep alarm berbasis biaya pada prefix proses | Cost model ditetapkan per domain, bukan sisa biaya token per prefix yang diprediksi. Tidak ada kendala success recall |
| **Cost-based early classification of time series** (Achenchabe dkk., 2021) | Keputusan "putuskan sekarang atau tunggu" dengan meminimalkan harapan biaya salah klasifikasi + biaya keterlambatan | Kerangka formal untuk menimbang biaya menunggu | Biaya keterlambatan berupa fungsi waktu yang diketahui, bukan biaya agent yang bergantung pada perilaku run |

### 7.3 Karya terkait tambahan

| Kelompok | Paper | Relevansi |
|---|---|---|
| Runtime guardrail | DreamGuard (2608.05695) | World model rekuren dengan skor *immediate hazard* + *prefix risk*, keputusan PASS/HOLD/BLOCK terkalibrasi. Fokus safety, bukan efisiensi |
| Runtime guardrail | AgentGuard (2609.16287) | Mempelajari guardrail eksekusi dari trajektori anomali coding agent |
| Runtime guardrail | Trajectory Graph Copilot (2607.27443) | Graf probabilistik + GNN untuk diagnosis error sebelum aksi dieksekusi |
| Budget control internal | Inference-Time Budget Control for LLM Search Agents (2605.05701) | Controller **di dalam** agent dengan skor Value-of-Information per aksi, domain QA multi-hop |
| Benchmark | MedAgentBench (2501.14654) | 300 task klinis, 100 profil pasien, lingkungan FHIR |

---

## 8. Research Gap dan Posisi Penelitian

**Gap utama.** Belum ada pendekatan yang menggabungkan P(sukses) dari prediktor eksternal dan prediksi sisa biaya dalam satu expected-value stop rule untuk agent black-box, dengan kalibrasi success recall pada agent yang belum terlihat saat training.

Beda dengan karya terdekat:

| Karya | Yang sudah dilakukan | Yang belum |
|---|---|---|
| EarlyEval, PrefixGuard, Sparse | Prediktor outcome eksternal dari prefix, stop dengan threshold probabilitas | Sisa biaya tidak masuk aturan keputusan |
| Doomed | Penghematan token pada recall 90/95% dengan jaminan sampel-hingga | Butuh hidden state (white-box); aturan per round tanpa sisa biaya |
| BAGEN | Estimasi interval sisa budget per step, early stop pada run gagal | Estimator berbasis LLM; tidak digabung dengan P(sukses) eksternal; tidak dikalibrasi terhadap success recall pada agent baru |
| Budget Guard | Interval sisa resource terkalibrasi + feasibility gate, wrapper CPU-only | Gate berbasis feasibility terhadap budget, bukan expected value dengan P(sukses) |
| Process monitoring, early classification | Alarm/keputusan dini berbasis cost model | Cost model tetap per domain; bukan sisa biaya per prefix LLM agent |

**Gap pendukung:**
1. Trade-off penghematan vs success recall sudah diukur untuk monitor white-box (Doomed) dan penghematan pada run gagal sudah diukur untuk estimator berbasis LLM (BAGEN). Trade-off ini **belum diukur untuk monitor black-box dengan aturan berbasis sisa biaya pada agent yang tidak terlihat saat training**.
2. Kontrol budget berbasis nilai sudah ada sebagai controller internal agent (VOI per aksi, 2605.05701), bukan monitor eksternal yang memutuskan abort.
3. Monitor dievaluasi per domain. Transfer lintas domain (coding → medis) belum diukur.

**Posisi.** Monitor eksternal, black-box, ringan (CPU). Prinsip alarm berbasis biaya diambil dari process monitoring dan early classification. Kebaruannya terbatas pada kombinasi P(sukses) eksternal + prediksi sisa biaya per prefix + kalibrasi success recall di level trajektori pada agent dan task baru. Klaim ini hanya berdiri kalau gain aturan keputusan (d − b, §10.4) terbukti ada; hasil Budget Guard pada task token menjadi alasan untuk tidak mengasumsikannya.

---

## 9. Kontribusi

1. **CARAMeL:** expected-value stop rule yang menggabungkan P(sukses) eksternal dan prediksi mean sisa biaya, dengan satu parameter yang dikalibrasi terhadap success recall di level trajektori. Metode ini backbone-agnostic.
2. **Dekomposisi gain dan analisis headroom:** empat konfigurasi (a/b/c/d) yang memisahkan nilai sisa biaya sebagai *sinyal kegagalan* dari nilai *aturan keputusan*, ditambah tiga varian oracle sebagai batas atas.
3. **Data biaya per step:** pipeline rekonstruksi token dan biaya USD per step untuk trajektori mini-SWE-agent multi-model, beserta laporan selisihnya terhadap usage yang tercatat di log. Dirilis jika lisensi data mengizinkan.
4. **Studi backbone dan transfer:** perbandingan LightGBM vs encoder neural dengan latent predictive pretraining, serta studi batas transfer SWE-bench → MedAgentBench.

**Komponen pendukung (tidak diklaim sebagai kebaruan):** analisis per jenis penyimpangan (§10.10.1) dan Action Guard (§10.10.2). Keduanya menghubungkan metode ke cakupan topik KP, yaitu mengenali agent yang keluar jalur atau terjebak loop, dan mencegah kerusakan pada sistem.

---

## 10. Metode: CARAMeL (Cost-Aware Dual-Head Monitor)

Metodologi digambarkan dalam tiga diagram workflow:

| Gambar | Isi | Subbagian |
|---|---|---|
| Gambar 1 | Workflow utama: Input → Proses → Output | §10.1–10.7 |
| Gambar 2 | Workflow ablasi backbone (latent predictive pretraining) | §10.8 |
| Gambar 3 | Alur online saat agent berjalan | §10.9 |

### 10.1 Workflow utama

![Gambar 1. Workflow utama CARAMeL](figures/fig1_main_workflow.png)

**Gambar 1.** Workflow utama dalam format Input → Proses → Output.

| Bagian | Komponen | Penjelasan |
|---|---|---|
| **Input** | SWE-bench Verified traces | Trajektori mini-SWE-agent (Bash Only) multi-model; jumlah model final ditentukan setelah audit data (§11) |
| | Outcome labels | Label resolved/failed dari harness SWE-bench, hanya dipakai Success Head |
| | Token counts per step | Dari usage di log atau hasil re-tokenisasi (§11.3); sumber fitur biaya dan target Remaining-Cost Head |
| **Proses** | Event Adapter | Mengubah format trajektori ke skema event terpadu (§11.5) |
| | Prefix Features | Fitur behavioral, biaya, dan teks per prefix (§10.6) |
| | Leave-one-agent-out split | Dua protokol: leave-one-agent-out dan agent × task disjoint (§12.1) |
| | Success Head | LightGBM classifier, P(sukses \| prefix) (§10.3) |
| | Remaining-Cost Head | LightGBM regresi mean (Tweedie atau log target + koreksi bias), target tanpa label (§10.3) |
| | Value-Based Stop Rule | Menggabungkan kedua head (§10.4) |
| | Threshold Calibration | Memilih parameter stop untuk success recall 90%/95% (§10.5) |
| | Baseline: Threshold Rule | Aturan threshold P(gagal) ala EarlyEval, dikalibrasi pada recall yang sama |
| **Output** | Cost-Aware Monitor | Dua head + aturan stop yang sudah dikalibrasi |
| | Evaluation | Token yang dihemat pada success recall yang sama, metode vs baseline (§12.4) |

> **Catatan membaca Gambar 1:** garis putus-putus menuju Baseline berasal dari **Success Head**. Baseline (a) tidak memakai Remaining-Cost Head. Baseline stacking (b) yang ditambahkan di revisi 1 belum tergambar.
>
> **Label Gambar 1 yang sudah tidak sesuai revisi 1:** "16 LLMs" (jumlah model menunggu audit data), "LightGBM quantile regression" (sekarang regresi mean), dan "Leave-one-agent-out split" (sekarang dua protokol split). Gambar perlu di-generate ulang sebelum dipakai di PPT.

### 10.2 Notasi dan definisi biaya

| Simbol | Arti |
|---|---|
| e_k | Event di step k (aksi + observasi + metadata token) |
| φ(τ₍:k₎) | Vektor fitur dari prefix sampai step k |
| s_j^in | Token input step j: **seluruh konteks** yang dikirim ke model pada step itu (system prompt, tool schema, seluruh riwayat percakapan) |
| s_j^out | Token output step j |
| s_j^cache | Bagian s_j^in yang dibaca dari cache provider (jika tercatat) |
| u_j | Biaya step j: s_j^in + s_j^out (token), atau dalam USD (di bawah) |
| c_k | Biaya kumulatif sampai step k: Σ_{j ≤ k} u_j |
| C_k | **Sisa biaya setelah step k:** Σ_{j = k+1}^{T} u_j |
| y | Outcome akhir (1 = resolved) |
| p_k | Prediksi P(y = 1 \| τ₍:k₎) dari Success Head |
| p'_k | Prediksi P(y = 1) dari classifier yang juga menerima ĉ_k sebagai fitur (stacking) |
| ĉ_k | Prediksi E[C_k \| τ₍:k₎] dari Remaining-Cost Head |

**Biaya dalam USD:**

```
u_j^USD = π_in · (s_j^in − s_j^cache) + π_cache · s_j^cache + π_out · s_j^out
```

π_in, π_cache, π_out adalah harga resmi per token dari provider, dengan tanggal pengambilan harga dicatat. Rupiah dihitung dengan kurs tetap yang disebutkan. Karena s_j^in memuat seluruh konteks, biaya per step naik seiring panjang run, sehingga step-step akhir lebih mahal daripada step awal.

### 10.3 Dua head

**Success Head.** Classifier biner p_k = P(y = 1 | φ(τ₍:k₎)). Dilatih dari pasangan (prefix, label akhir), dengan bobot 1/(T + 1) per prefix supaya trajektori panjang tidak mendominasi (mengikuti EarlyEval), lalu dikalibrasi dengan Platt scaling.

**Remaining-Cost Head.** Memprediksi **mean** sisa biaya, ĉ_k ≈ E[C_k | φ(τ₍:k₎)]. Targetnya dihitung langsung dari trajektori, tanpa label outcome. Dua opsi dibandingkan di fold validasi:
- objektif Tweedie di LightGBM, langsung pada skala asli;
- regresi pada log(1 + C_k), lalu dikembalikan ke skala asli dengan koreksi smearing: ĉ_k = exp(ŷ_k) · S − 1, dengan S = rata-rata exp(residual) di data training.

Regresi kuantil (misalnya q = 0,1 dan 0,9) dilatih terpisah **hanya untuk interval ketidakpastian**, tidak masuk aturan keputusan utama.

**Stacking classifier (untuk konfigurasi b dan d).** p'_k dilatih dengan fitur φ ditambah ĉ_k. ĉ_k yang dipakai sebagai fitur harus berasal dari prediksi **out-of-fold (cross-fitting)**, supaya classifier tidak melihat sisa biaya yang bocor dari trajektori yang sama.

### 10.4 Aturan stopping dan dekomposisi gain

Empat konfigurasi dibandingkan pada success recall yang sama:

| Konfigurasi | Aturan stop di step k | Informasi sisa biaya |
|---|---|---|
| (a) Threshold | 1 − p_k ≥ f | Tidak ada |
| (b) Threshold + stacking | 1 − p'_k ≥ f | Sebagai fitur classifier |
| (c) Value rule | p_k < τ · ĉ_k | Dalam aturan keputusan |
| (d) Value rule + stacking | p'_k < τ · ĉ_k | Sebagai fitur dan dalam aturan |

Selisih yang dilaporkan:
- **b − a:** gain dari ĉ sebagai sinyal kegagalan. Ini bisa dicapai classifier biasa dan **bukan** kontribusi CARAMeL.
- **d − b:** gain dari aturan keputusan berbasis nilai di atas informasi yang sama. **Ini kontribusi utama dan harus terbukti ada.**
- c − a dilaporkan sebagai pelengkap.

**Asal value rule.** Misalkan R adalah nilai sebuah run sukses dalam satuan biaya. Nilai harapan melanjutkan run adalah p_k · R − ĉ_k. Run dihentikan jika p_k · R < λ · ĉ_k, yang setara dengan p_k < τ · ĉ_k untuk τ = λ / R. Karena R konstan, aturan ini hanya punya satu parameter, sama seperti baseline. Intuisinya: dua run dengan p_k sama mendapat keputusan berbeda; run dengan sisa biaya besar dihentikan lebih cepat.

**Tiga varian oracle (batas atas):**

| Oracle | Yang diganti dengan nilai sebenarnya |
|---|---|
| O-cost | ĉ_k → C_k (p_k tetap prediksi) |
| O-outcome | p_k → y (ĉ_k tetap prediksi) |
| O-both | Keduanya |

Catatan: dengan y yang sebenarnya, value rule menghentikan semua run gagal pada step pertama setelah warm-up, terlepas dari nilai ĉ. O-outcome dan O-both karena itu identik di bawah aturan murni, dan berfungsi sebagai batas atas global. Perbandingan yang informatif untuk klaim cost-aware adalah O-cost terhadap (c) dan (d).

**Pengaman:**
- *Warm-up:* tidak ada keputusan stop sebelum step k_min (misal 3–5).
- *Opsional:* stop hanya jika kondisi terpenuhi m step berturut-turut.

### 10.5 Kalibrasi di level trajektori

**Kejadian yang dikalibrasi.** Success recall adalah kejadian di level trajektori: run sukses dianggap "selamat" jika aturan **tidak pernah** terpicu sepanjang run. Karena itu kalibrasi dilakukan per trajektori, bukan per step.

Untuk value rule, setiap run sukses i punya nilai kritis τ_i = min_{k ≥ k_min} p_k / ĉ_k. Run i distop jika dan hanya jika τ > τ_i. Parameter τ dipilih sebagai kuantil (1 − ρ\*) dari τ_i pada run sukses di fold kalibrasi. Untuk baseline threshold, nilai kritisnya f_i = max_{k ≥ k_min} (1 − p_k), dan f dipilih sebagai kuantil ρ\* dari f_i. Cara ini sama untuk keempat konfigurasi.

**Pelaporan.** Recall empiris pada agent uji beserta interval Clopper–Pearson 95%. Tidak ada klaim jaminan pada eksperimen utama, karena agent uji berbeda dari agent di fold kalibrasi.

**Varian kalibrasi ulang.** τ dikalibrasi ulang dengan 10, 25, atau 50 run berlabel dari agent uji, pada task yang disjoint dari task uji. Dilaporkan berapa recall dan penghematan yang berubah dibanding kalibrasi tanpa data agent uji.

**Kebutuhan sampel.** Jumlah run sukses minimum di fold kalibrasi supaya batas bawah Clopper–Pearson satu sisi (α = 0,05) mencapai target:

| Run sukses yang ikut terhenti | Target 0,90 | Target 0,95 |
|---|---|---|
| 0 | 29 | 59 |
| 1 | 46 | 93 |
| 2 | 61 | 124 |
| 3 | 76 | 153 |

Agent dengan resolve rate 20% di 500 task hanya punya ±100 run sukses, dan jumlahnya turun lagi setelah split task-disjoint. **Strategi default:** pooling run sukses dari seluruh agent training (task-disjoint dari task uji), dengan stratifikasi per agent supaya agent dengan resolve rate tinggi tidak mendominasi. Untuk setiap agent uji dilaporkan jumlah run sukses kalibrasi yang dipakai dan strategi mana yang berlaku.

**Transfer (MedAgentBench).** Recall empiris dan hasil kalibrasi ulang dengan sedikit label, tanpa klaim jaminan.

### 10.6 Fitur

Mengikuti keluarga fitur EarlyEval **tanpa fitur referensi**:

| Keluarga | Contoh |
|---|---|
| Behavioral: activity counts | Jumlah step, aksi per kategori (view, search, edit, test, run, submit), panjang teks |
| Behavioral: last step | Kategori aksi terakhir, error/traceback, test pass/fail |
| Behavioral: event timing | Step pertama dan jarak sejak edit/test/error terakhir |
| Behavioral: working pattern | Aksi berulang, streak tanpa edit, rasio read per edit, rasio edit per test |
| Behavioral: error & test status | Jenis error yang pernah muncul, tren jumlah test gagal |
| Biaya | Token kumulatif input/output, ukuran konteks step terakhir (s_k^in), laju pertumbuhan konteks per step |
| Textual | TF-IDF + SVD dari task, aksi, dan observasi (keluarga sekunder). Teks task diablasi terpisah (E5) |

Fitur biaya kumulatif penting untuk Remaining-Cost Head. Untuk MedAgentBench, fitur behavioral dipetakan ke kategori abstrak (`read`, `write`, `execute`, `search`, `finish`) lewat adapter.

### 10.7 Backbone

| Backbone | Peran |
|---|---|
| **LightGBM** (classifier + regresi kuantil) | **Metode utama.** Konsisten dengan temuan EarlyEval bahwa LightGBM mendominasi MLP dan LR |
| GRU kausal | Ablasi, mendekati PrefixGuard |
| Transformer kausal kecil (±1–5 juta parameter) | Ablasi |
| GRU/Transformer + latent predictive pretraining | Ablasi (§10.8) |

Aturan stopping berbasis nilai berlaku untuk backbone mana pun. Kontribusi utama tidak bergantung pada kemenangan backbone neural.

### 10.8 Workflow ablasi: latent predictive pretraining (gaya JEPA)

![Gambar 2. Workflow ablasi backbone](figures/fig2_backbone_ablation.png)

**Gambar 2.** Stage 1 melatih encoder tanpa label outcome. Stage 2 memakai encoder tersebut untuk dua head dan aturan stop yang sama dengan Gambar 1. Strip bawah menunjukkan lima backbone yang dibandingkan.

**Stage 1: Pretraining (label-free)**

| Komponen | Fungsi |
|---|---|
| Step k / Step k+1 | Input per step: event (kategori, status, biaya) + embedding teks observasi |
| Context Encoder | GRU/Transformer kausal, menghasilkan representasi laten z_k dari prefix sampai step k |
| Predictor | Memprediksi laten step berikutnya: ẑ_{k+1} = g(z_k) |
| Target Encoder | Salinan EMA dari Context Encoder, menghasilkan target z̄_{k+1} dari step k+1 |
| Latent Loss | ‖ẑ_{k+1} − sg(z̄_{k+1})‖², dengan stop-gradient di sisi target |
| Remaining-Cost Loss | Loss auxiliary: regresi sisa biaya dari z_k (target tetap tanpa label) |

**Stage 2: Fine-tuning.** Bobot Context Encoder menginisialisasi Encoder, lalu Success Head dan Remaining-Cost Head dilatih di atasnya dan diumpankan ke Value-Based Stop Rule.

**Backbone yang dibandingkan:** LightGBM, GRU, GRU + pretraining, Transformer, Transformer + pretraining. Kelimanya memakai aturan stop dan protokol kalibrasi yang sama.

> **Catatan membaca Gambar 2:** panah "initialize" pada gambar tergambar dari arah Predictor. Yang diinisialisasi ke Stage 2 adalah **bobot Context Encoder**; Predictor dan Target Encoder dibuang setelah pretraining.

Catatan desain:
- Objektif laten dipilih karena prediksi event diskrit berikutnya terlalu trivial (vocab kecil, entropi rendah).
- **Catatan posisi:** DreamGuard juga memprediksi latent state berikutnya, untuk safety dengan label hazard. Di sini pretraining tidak memakai label dan targetnya outcome tugas. Ini diposisikan sebagai ablasi, bukan klaim kebaruan.
- Biaya runtime tetap kecil: satu token per step, KV cache atau hidden state rekuren, window maksimum 128 step.

### 10.9 Alur online

![Gambar 3. Alur online monitor saat agent berjalan](figures/fig3_online_flow.png)

**Gambar 3.** Monitor membaca event setiap step dari loop agent–environment, lalu memutuskan apakah run dilanjutkan atau dihentikan.

| Langkah | Komponen | Penjelasan |
|---|---|---|
| 1 | LLM Agent ↔ Environment | Agent (Ollama/API) mengirim action ke server FHIR dan menerima observation |
| 2 | Event Adapter | Mengubah step event ke skema terpadu |
| 3 | Feature Update | Memperbarui fitur prefix secara inkremental, tanpa menghitung ulang dari awal |
| 4 | Two Heads | Menghitung p_k dan ĉ_k |
| 5 | Value-Based Stop Rule | Menerapkan p_k < τ · ĉ_k, hanya setelah warm-up |
| 6 | Stop? | **No:** agent lanjut ke step berikutnya. **Yes:** tergantung mode |
| 7a | Abort Run (enforce mode) | Run dihentikan |
| 7b | Log Only (shadow mode) | Keputusan hanya dicatat; agent tetap berjalan sampai selesai |
| 8 | Decision Log | Skor, keputusan, dan 3 fitur dengan kontribusi terbesar terhadap keputusan stop disimpan per step |

**Mode shadow** dipakai untuk semua evaluasi offline dan untuk run live pertama. Karena agent tetap berjalan sampai selesai, penghematan token dan false stop bisa dihitung secara counterfactual.

**Action Guard** berada di jalur action dan memeriksa aksi tulis sebelum dieksekusi di MedAgentBench (§10.10.2). Tag "demo" pada Gambar 3 dibuat sebelum komponen ini dievaluasi; sekarang Action Guard dievaluasi sebagai komponen pendukung (E9).

### 10.10 Komponen pendukung

#### 10.10.1 Analisis per jenis penyimpangan

Tujuannya menunjukkan *jenis* run gagal yang dihentikan monitor, bukan hanya jumlah token yang dihemat.

| Jenis | Definisi operasional (rule-based) |
|---|---|
| Loop | Aksi dengan `args_hash` sama berulang ≥ n kali dalam window w step |
| Error streak | ≥ n step berturut-turut dengan `obs_status = error` |
| No-progress | ≥ n step tanpa aksi tulis baru atau file/resource baru yang disentuh |
| Lainnya | Gagal tanpa pola di atas (umumnya kegagalan semantik, misalnya patch salah) |

**Pelabelan.** Detektor rule-based yang sama dengan baseline dijalankan post-hoc pada trajektori lengkap. Step pertama ketika aturan terpenuhi dicatat sebagai **titik mulai penyimpangan**. Satu trajektori boleh punya lebih dari satu label.

**Validasi.** 100–150 trajektori gagal dianotasi manual untuk mengukur precision label rule-based. Kalau precision rendah untuk satu kategori, definisinya direvisi sebelum analisis.

**Yang dilaporkan per kategori:** coverage (fraksi run yang dihentikan), step saved, dan jarak antara step stop dan titik mulai penyimpangan. Jarak negatif berarti monitor berhenti sebelum pola penyimpangan muncul.

**Alasan keputusan.** Untuk setiap keputusan stop, kontribusi fitur dari LightGBM (`pred_contrib`, setara SHAP) disimpan di Decision Log. Analisis ini memeriksa apakah keputusan stop pada kategori loop memang dipicu fitur pengulangan, bukan fitur lain yang kebetulan berkorelasi.

#### 10.10.2 Action Guard

**Alasan.** Keputusan stop CARAMeL bersifat probabilistik dan baru aktif setelah warm-up. Satu aksi tulis yang salah, misalnya order obat ke pasien yang keliru, bisa terjadi sebelum itu. Aksi seperti ini perlu dicegah secara deterministik pada level aksi, bukan diprediksi pada level trajektori. Karena itu Action Guard melengkapi monitor, bukan menggantikannya.

**Aturan precondition (contoh):**

| Aturan | Kondisi blokir |
|---|---|
| Read-before-write | POST ke resource pasien tanpa GET pasien tersebut sebelumnya |
| Konsistensi pasien | ID pasien pada POST berbeda dengan ID pasien di instruksi task |
| Duplikasi | POST order identik dengan order yang sudah dibuat dalam run yang sama |
| Validitas nilai | Nilai di luar rentang yang diizinkan skema FHIR untuk field tersebut |

**Evaluasi (E9).** 20–30 skenario uji disusun dari kategori task MedAgentBench yang memuat aksi tulis, dengan variasi yang memancing aksi berbahaya (pasien ambigu, order yang sudah ada). Aksi tulis sah dari run normal dipakai untuk mengukur false block. Aturan bersifat spesifik domain dan tidak diklaim general.

---

## 11. Data dan Benchmark

Tahap ini adalah prasyarat seluruh eksperimen. Prosedur audit, rekonstruksi, dan kriteria lolos ada di `DATA_AUDIT.md`.

### 11.1 Status data EarlyEval

Repo `inphotoo/earlyeval` adalah **code-only release** (dicek 20 Oktober 2026). README-nya menyatakan bahwa parquet trajektori SWE mentah, `prefix_table*.parquet`, `step_table.parquet`, model terlatih, dan cache tokenizer tidak disertakan; reproduksi meminta pengguna menyediakan sendiri direktori parquet trajektori SWE-bench Verified. Hugging Face, Zenodo, dan supplementary paper masih perlu dicek (D0.1 di `DATA_AUDIT.md`). Sampai ada bukti sebaliknya, pool EarlyEval dianggap tidak tersedia.

### 11.2 Kandidat sumber trajektori SWE-bench

**Kriteria seleksi:** banyak model pada satu scaffold dan versi scaffold yang sama (syarat leave-one-agent-out), label resolved dari harness resmi, isi pesan per step, dan lisensi yang jelas.

| Sumber | Isi | Peran | Catatan |
|---|---|---|---|
| **SWE-bench Bash Only** (leaderboard resmi) | SWE-bench Verified, semua model dijalankan dengan mini-SWE-agent dalam lingkungan bash minimal | **Kandidat utama** | Unduhan lewat bucket S3 `swe-bench-experiments/bash-only`, butuh akun AWS. Versi mini-SWE-agent berbeda antar submission (termasuk migrasi v1 → v2), jadi model dikelompokkan per versi mayor |
| `nvidia/Open-SWE-Traces` | Trajektori dari OpenHands dan SWE-agent | Kandidat kedua | Hitung jumlah model per scaffold sebelum dipakai |
| `nebius/SWE-rebench-openhands-trajectories` | Satu model, scaffold OpenHands | **Transfer lintas scaffold**, bukan evaluasi utama | |
| Koleksi komunitas di Hugging Face (format mini-SWE-agent) | Bervariasi | Cadangan | Provenance, versi scaffold, dan lisensi harus dicek satu per satu |

**Format mini-SWE-agent.** File `.traj.json` versi baru menyimpan usage per call di `messages[].extra.response.usage` (prompt_tokens, completion_tokens, dan jika ada, cached tokens), plus ringkasan di `info.model_stats` (api_calls, instance_cost). Format lama menyimpan trajektori `.traj` dan usage di file `.info.log` terpisah. Adapter harus menangani keduanya.

### 11.3 Rekonstruksi token dan biaya

Dipakai hanya jika usage per step tidak tercatat.

1. **Input token per step** = tokenisasi seluruh konteks yang dikirim pada step itu: system prompt, tool schema (jika ada), dan semua pesan sebelumnya, dengan chat template model yang bersangkutan.
2. **Output token per step** = tokenisasi pesan assistant di step itu.
3. **Tokenizer dicatat per model.** Tokenizer resmi dipakai jika tersedia. Jika tidak (model tertutup tanpa tokenizer publik), dipakai proxy yang dicatat eksplisit, dan model tersebut ditandai di semua tabel.
4. **Reasoning token** yang tidak tersimpan di log tidak bisa direkonstruksi; dicatat sebagai keterbatasan per model.
5. **Validasi:** jika log memuat total usage atau `instance_cost`, hasil rekonstruksi dibandingkan dengan nilai tersebut. Selisih relatif per model dilaporkan (median dan persentil 90).
6. **Biaya USD** dihitung dengan tabel harga resmi per model (input, cached input, output) beserta tanggal pengambilan harga.
7. **Sensitivity analysis:** semua hasil biaya dilaporkan dengan dan tanpa caching.

### 11.4 MedAgentBench (live, studi batas transfer)

- 300 task klinis dari 10 kategori, 100 profil pasien, server FHIR (HAPI) dalam Docker.
- Agent dijalankan dengan qwen2.5-7B, llama3.1-8B (Ollama), dan 1 model API. Untuk run live, usage per call dicatat langsung, jadi tidak perlu rekonstruksi.
- **Pilot run di awal** untuk mengecek success rate dan panjang trajektori. EarlyEval membuang trajektori di bawah 10 step karena sinyalnya kurang. Jika sebagian besar trajektori MedAgentBench pendek, cakupan RQ3 diperkecil.
- **Skenario Action Guard:** 20–30 variasi task dengan aksi tulis berbahaya, ditambah aksi tulis sah dari run normal (§10.10.2).

### 11.5 Skema event terpadu

```json
{
  "run_id": "...", "agent_id": "model+scaffold", "scaffold_version": "mini-swe-agent-1.x",
  "task_id": "...", "step": 7,
  "action_category": "execute", "tool_name": "bash", "args_hash": "a91f...",
  "is_write": false,
  "obs_status": "error", "error_type": "traceback", "test_result": "fail",
  "obs_len": 1840,
  "tokens_in": 12034, "tokens_out": 412, "tokens_cached": 9800,
  "tokens_source": "log | retokenized", "tokenizer": "...",
  "cost_usd": 0.0213, "price_date": "2026-10-xx",
  "elapsed_ms": 3100
}
```

Satu adapter per sumber (mini-SWE-agent v1 dan v2, OpenHands, MedAgentBench). Skema ini bisa dipetakan ke atribut span OpenTelemetry; instrumentasi OTel SDK pada run live bersifat opsional.

---

## 12. Protokol Eksperimen

### 12.1 Pembagian data

Dua protokol dilaporkan berdampingan:

| Protokol | Cara | Menguji |
|---|---|---|
| **P1: Leave-one-agent-out** | Setiap fold menahan satu agent; training dari agent lain. Task yang sama boleh muncul di training lewat run agent lain | Generalisasi ke agent baru (setara EarlyEval) |
| **P2: Agent × task disjoint** | P1 dikombinasikan dengan GroupKFold (5 fold) pada `task_id`: agent uji **dan** task uji tidak muncul di training | Generalisasi ke agent baru pada task baru, sesuai kondisi deployment |

Aturan tambahan:
- Semua prefix dari satu trajektori berada di satu sisi split.
- **Fold kalibrasi task-disjoint dari fold uji** (dan dari fold training) di kedua protokol.
- **Ablasi tanpa teks task** di P1 dan P2. Selisih P1 − P2 dan selisih dengan/tanpa teks task menunjukkan seberapa besar monitor bergantung pada hafalan tingkat kesulitan task dari run agent lain.
- **Pretraining (ablasi neural):** task dan agent uji tidak boleh ikut, walaupun tanpa label.

### 12.2 Baseline

| Kelompok | Baseline |
|---|---|
| Shortcut | Panjang/biaya kumulatif saja; identitas model saja |
| Tanpa learning | Rule-based (loop, error streak, budget) |
| Learned, aturan threshold | (a) EarlyEval failure-only tanpa fitur referensi; (b) threshold pada classifier stacking dengan ĉ; PrefixGuard-style GRU; Sparse-style attention |
| Learned, aturan nilai | (c) dan (d), **metode usulan** dengan LightGBM |
| Batas atas | O-cost, O-outcome, O-both (§10.4) |

### 12.3 Daftar eksperimen

| ID | Eksperimen | Menjawab |
|---|---|---|
| **D0** | **Audit dan pre-processing data (prasyarat):** seleksi sumber, normalisasi, rekonstruksi token, laporan validasi (`DATA_AUDIT.md`) | Data aman dipakai? |
| **E0** | **Uji kelayakan oracle (setelah D0):** O-cost dibanding (a) dan (b), dengan p_k dari LightGBM sederhana | Apakah informasi sisa biaya punya headroom untuk aturan keputusan? |
| E1 | Dekomposisi utama a/b/c/d pada backbone LightGBM, di P1 dan P2 | RQ1 |
| E2 | Kualitas head sisa biaya: MAE dan bias mean di skala asli, Tweedie vs log + smearing, coverage interval kuantil, per fraksi trajektori | RQ1, RQ2 |
| E3 | Gap terhadap tiga varian oracle | RQ2 |
| E4 | Ablasi backbone: LightGBM vs GRU vs Transformer, masing-masing ± latent predictive pretraining | RQ2 |
| E5 | Ablasi fitur dan uji shortcut: tanpa fitur biaya, tanpa textual, **tanpa teks task**, P1 vs P2, AUROC per agent, baseline panjang/identitas | Validitas |
| E6 | Transfer ke MedAgentBench: zero-shot, lalu kalibrasi ulang dengan 10/25/50 run berlabel; recall empiris + CI | RQ3 |
| E7 | Overhead runtime live: ms per step dan persentase terhadap waktu per step agent | Kelayakan deployment |
| E8 | Analisis per jenis penyimpangan: coverage, step saved, dan jarak ke titik mulai penyimpangan per kategori; validasi label manual | RQ4 |
| E9 | Action Guard pada skenario uji MedAgentBench: block rate dan false-block rate | RQ5 |
| E10 | Sensitivitas satuan biaya: token vs USD, dengan dan tanpa caching; kalibrasi ulang 10/25/50 run untuk agent SWE | RQ1, RQ3 |

**Keputusan setelah E0:** jika O-cost tidak memberi gain yang berarti di atas (b) pada recall yang sama (misal < 2–3 poin persen token), klaim aturan keputusan tidak bisa dipertahankan. Arah kontribusi didiskusikan ulang dengan pembimbing sebelum membangun head biaya lengkap. Hasil Budget Guard pada task token (3–7%) membuat skenario ini realistis.

### 12.4 Metrik

| Metrik | Definisi |
|---|---|
| **Success recall** | Fraksi episode sukses yang tidak pernah dihentikan sepanjang run, dengan interval Clopper–Pearson 95% |
| **Token saved (in/out)** | 1 − Σtoken dengan monitor / Σtoken tanpa monitor |
| **USD saved** | Analog dalam USD, dengan dan tanpa caching |
| **Gain dekomposisi** | Selisih Savings@ρ\* antara b − a, d − b, c − a |
| **Step saved** | Analog untuk jumlah step |
| **Savings@ρ\*** | Token saved pada success recall 90% dan 95% |
| **AUSC** | Luas di bawah kurva token saved vs success recall |
| **Failure precision** | Dari run yang dihentikan, fraksi yang memang gagal |
| **Coverage** | Fraksi run yang dihentikan sebelum selesai |
| **AUROC @ 25/50/75%** | Kualitas head sukses saat baru sebagian trajektori terlihat |
| **MAE, bias mean, interval coverage** | Kualitas head sisa biaya di skala asli |
| **Overhead** | Milidetik per step monitor (CPU) |
| **Jarak ke onset** | Step stop dikurangi titik mulai penyimpangan, per kategori (E8) |
| **Block rate** | Fraksi aksi tulis berbahaya yang diblokir Action Guard (E9) |
| **False-block rate** | Fraksi aksi tulis sah yang ikut diblokir (E9) |

---

## 13. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Data trajektori dengan banyak model satu scaffold tidak tersedia atau tidak bisa diakses | Seluruh evaluasi utama tertunda | D0 di minggu 1–2; kandidat cadangan di §11.2; akun AWS untuk S3 Bash Only |
| Versi scaffold heterogen antar model | Leave-one-agent-out tercampur efek scaffold | Kelompokkan per versi mayor; versi dicatat di skema event |
| Gain oracle kecil / d − b ≈ 0 (sejalan dengan hasil Budget Guard pada task token) | Kontribusi utama tidak terbukti | E0 segera setelah D0; diskusi arah dengan pembimbing; laporkan sebagai temuan negatif yang terukur |
| Run sukses kalibrasi tidak cukup untuk target 0,95 | Recall tidak bisa dilaporkan dengan interval yang sempit | Pooling lintas agent training; laporkan target 0,90 berdampingan |
| Sisa biaya sulit diprediksi | Gain jauh di bawah oracle | Regresi kuantil, fitur biaya kumulatif; laporkan gap prediksi vs oracle (E3) |
| Backbone neural kalah dari LightGBM | Ablasi negatif | Kontribusi tidak bergantung pada backbone neural |
| Shortcut panjang/identitas model | Klaim akurasi semu | Baseline shortcut wajib, leave-one-agent-out, AUROC per agent |
| Usage per step tidak tercatat atau tokenizer model tertutup tidak tersedia | Biaya tidak akurat | Re-tokenisasi seluruh konteks per step; bandingkan dengan total usage/cost di log; tandai model dengan tokenizer proxy |
| Batas observability (kegagalan semantik tidak terlihat dari perilaku) | Batas atas AUROC rendah | Diperlakukan sebagai ekspektasi (mengacu PrefixGuard) |
| MedAgentBench pendek / success rate model 7B rendah | RQ3 kosong atau tidak bisa dikalibrasi | Pilot run awal; RQ3 bisa dipangkas menjadi studi kasus |
| Transfer coding → medis gagal | RQ3 negatif | Diposisikan sebagai studi batas, bukan klaim utama |
| Label jenis penyimpangan dari rule-based tidak akurat | Analisis RQ4 bias | Validasi manual 100–150 trajektori; revisi definisi sebelum analisis |
| Skenario Action Guard terkesan buatan | RQ5 dianggap lemah | Skenario diturunkan dari kategori task asli; dilaporkan sebagai uji fungsional, bukan klaim generalisasi |

---

## 14. Jadwal

Disusun ulang mulai 20 Oktober 2026 (±10 minggu tersisa).

| Minggu | Kegiatan | Deliverable |
|---|---|---|
| 1 | D0: audit sumber data (EarlyEval HF/Zenodo/supplementary, Bash Only S3, Open-SWE-Traces), akses AWS, inventaris model per versi scaffold | Tabel inventaris data, keputusan sumber |
| 2 | D0: adapter v1/v2, normalisasi ke skema event, rekonstruksi token dan biaya, laporan validasi data | Dataset ter-normalisasi, laporan validasi |
| 3 | Fitur prefix; split P1/P2; baseline (a); **E0** (O-cost vs a/b) | Hasil E0, keputusan arah |
| 4 | Remaining-Cost Head (Tweedie vs log + smearing); stacking cross-fitted; kalibrasi trajektori | E2 awal |
| 5 | **E1** dekomposisi a/b/c/d di P1 dan P2; E3; E5 | Hasil utama RQ1–RQ2 |
| 6 | Baseline shortcut, rule-based, PrefixGuard-style, Sparse-style; label jenis penyimpangan dan anotasi manual; E8; E10 | Tabel baseline, hasil RQ4 |
| 7 | E4 ablasi backbone neural (bagian pertama yang dipangkas jika waktu sempit) | Hasil ablasi |
| 8 | Setup MedAgentBench; pilot run; adapter medis; Action Guard dan skenario uji | Data pilot, skenario E9 |
| 9 | Run live mode shadow; E6, E7, E9 | Hasil RQ3, RQ5 |
| 10 | Penulisan paper/laporan; rapikan repo dan artefak data | Draft paper, repo |

## 15. Pemetaan ke Slide PPT

| Slide | Isi | Bagian README |
|---|---|---|
| 1 | Judul | Judul |
| 2–3 | Latar Belakang | §2 |
| 4 | Rumusan Masalah | §3 |
| 5 | Tujuan & Batasan | §4, §5 |
| 6 | Dasar Teori | §6 |
| 7–8 | SOTA (6 referensi utama) + budget-aware & cost-aware stopping + karya terkait | §7 |
| 9 | Research Gap & Kontribusi | §8, §9 |
| 10 | Metodologi: workflow utama Input → Proses → Output (Gambar 1) | §10.1 |
| 11 | Dua head + aturan stopping berbasis nilai | §10.3–10.5 |
| 12 | Workflow ablasi backbone (Gambar 2) | §10.7–10.8 |
| 13 | Alur online + komponen pendukung (Gambar 3) | §10.9–10.10 |
| 14 | Data & Benchmark (sumber, rekonstruksi biaya) | §11 |
| 15 | Protokol split, dekomposisi a/b/c/d, eksperimen & metrik | §12, §10.4 |
| 16 | Jadwal | §14 |
| 17 | Risiko & Ekspektasi Hasil | §13 |

**Judul di slide 1:** *CARAMeL: Cost-Aware Early Stopping untuk Runtime Monitoring LLM Agent Berbasis Sinyal Perilaku* (versi EN untuk paper: *CARAMeL: Cost-Aware Early Stopping for Runtime Monitoring of LLM Agents*)

---

## 16. Hal yang Harus Diverifikasi

- [x] Repo `inphotoo/earlyeval`: code-only, trajektori dan step table tidak dirilis (dicek 20 Okt 2026).
- [ ] Data EarlyEval di Hugging Face, Zenodo, dan supplementary paper.
- [ ] Akses bucket S3 SWE-bench Bash Only; jumlah model per versi mini-SWE-agent; lisensi trajektori.
- [ ] Apakah usage per call tercatat di semua submission Bash Only yang dipakai.
- [ ] Jumlah model per scaffold di Open-SWE-Traces.
- [ ] Baca versi lengkap Budget Guard (OpenReview `0ScUnF7ZfI`): fitur interval, definisi feasibility gate, environment token, protokol split. Kolom "beda dengan CARAMeL" di §7.2 dan §8 dikonfirmasi setelahnya.
- [ ] Baca penuh BAGEN, Teinemaa dkk. (2018), Fahrenkrog-Petersen dkk. (2022), dan Achenchabe dkk. (2021) untuk memastikan ringkasan di §7.2 tepat.
- [ ] Diskusikan dengan pembimbing: O-outcome dan O-both identik di bawah value rule murni (§10.4). Apakah cukup dilaporkan sebagai batas atas global?
- [ ] Batas round dan distribusi panjang trajektori MedAgentBench.
- [ ] Success rate qwen2.5-7B dan llama3.1-8B di MedAgentBench (pilot).
- [ ] Tabel harga resmi per model (input, cached input, output) dengan tanggal; kurs Rupiah yang dipakai.
- [ ] Generate ulang Gambar 1 sesuai label revisi 1.
- [ ] Cek tabrakan nama "CARAMeL" di GitHub, arXiv, dan PyPI sebelum repo dan paper dipublikasikan.
- [ ] Tentukan nilai n dan w untuk definisi operasional loop, error streak, dan no-progress dari distribusi data.

---

## 17. Referensi

**Referensi utama (Excel SOTA + EarlyEval)**
- PrefixGuard. arXiv:2605.06455.
- AgentTether. arXiv:2607.06273.
- When Evidence is Sparse: early failure alerting for multi-turn agent trajectories. arXiv:2606.05414.
- Doomed from the Start: Early Abort of LLM Agent Episodes via a Recall-Controlled Probe Cascade. arXiv:2607.06503.
- Early Diagnosis of Wasted Computation in Multi-Agent LLM Systems via Failure-Aware Observability. arXiv:2606.01365.
- EarlyEval: Cheaper Agent Evaluation via Early Outcome Prediction. arXiv:2609.02783.

**Budget-aware agent dan stopping berbasis biaya**
- BAGEN: Are LLM Agents Budget-Aware? arXiv:2606.00198.
- He dkk. Budget Guard: Calibrated Resource Control for Long-Horizon LLM Agents. NeurIPS 2026 Workshop *Who Verifies the Agents?* OpenReview `0ScUnF7ZfI`.
- Teinemaa, Tax, de Leoni, Dumas, Maggi. Alarm-Based Prescriptive Process Monitoring. BPM Forum 2018.
- Fahrenkrog-Petersen, Tax, Teinemaa, Dumas, de Leoni, Maggi, Weidlich. Fire Now, Fire Later: Alarm-Based Systems for Prescriptive Process Monitoring. Knowledge and Information Systems, 2022.
- Achenchabe, Bondu, Cornuéjols, Dachraoui. Early Classification of Time Series: Cost-Based Optimization Criterion and Algorithms. Machine Learning, 2021.

**Karya terkait**
- DreamGuard: Efficient Runtime Guardrail for LLM Agents via Risk-Aware World Model. arXiv:2608.05695.
- AgentGuard: Learning Execution Guardrails from Anomalous Coding-Agent Trajectories. arXiv:2609.16287.
- Leveraging Trajectory Graphs for Pre-Execution Error Diagnosis in Agentic LLM Systems. arXiv:2607.27443.
- Inference-Time Budget Control for LLM Search Agents. arXiv:2605.05701.

**Benchmark dan data**
- MedAgentBench: A Realistic Virtual EHR Environment to Benchmark Medical LLM Agents. arXiv:2501.14654.
- SWE-bench: Can Language Models Resolve Real-world GitHub Issues? (Jimenez et al., ICLR 2024).
- SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. arXiv:2405.15793.
- SWE-bench Bash Only leaderboard (mini-SWE-agent). swebench.com/bash-only.
- mini-SWE-agent. github.com/SWE-agent/mini-swe-agent.
- Open-SWE-Traces (NVIDIA). arXiv:2606.16038.
- `nebius/SWE-rebench-openhands-trajectories` (Hugging Face).
