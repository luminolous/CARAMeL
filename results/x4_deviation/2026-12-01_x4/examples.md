# X4: contoh run (P2, ρ* = 0,90)

Dipilih acak dengan seed EK3 (20261102) dari sel masing-masing, bukan dipilih manual. Tabel memuat step sampai step berhenti; run panjang diringkas menjadi 5 step pertama dan 15 step terakhir. `action_text` dipotong 100 karakter. Kolom (b) stop: 1 − p' ≥ θ_b; kolom (d) stop: p'/ĉ < τ_d (ambang kalibrasi fold, berlaku mulai k_min = 3).

## Hanya (d): `gpt-5-mini::django__django-13158`

agent `gpt-5-mini`, T = 29 step, 0.42 Mtok, exit `Submitted`, berhenti di step 19 (0.66 T), token dipotong 0.25 Mtok (0.58). Flag heuristik pada run lengkap: loop tidak, error_streak tidak, no_progress ya.

| step | kategori | action_text | obs_status | c_tok (k) | p' | ĉ (k) | (b) stop | (d) stop |
|---|---|---|---|---|---|---|---|---|
| 1 | view | ls -la | ok | 1k | 0.766 | 391k |  |  |
| 2 | search | grep -R "def none" -n django \| head | ok | 4k | 0.734 | 1056k |  |  |
| 3 | view | sed -n '1,240p' django/db/models/query.py | ok | 6k | 0.753 | 714k |  |  |
| 4 | view | sed -n '240,560p' django/db/models/query.py | ok | 10k | 0.740 | 787k |  |  |
| 5 | search | grep -n "class EmptyQuerySet" -n django -R \|\| true | ok | 17k | 0.728 | 791k |  |  |
| 6 | view | sed -n '1360,1460p' django/db/models/query.py | ok | 24k | 0.716 | 1025k |  |  |
| 7 | view | sed -n '880,980p' django/db/models/query.py | ok | 31k | 0.710 | 1064k |  |  |
| 8 | search | grep -n "def set_empty" -n django \| head | ok | 40k | 0.708 | 1313k |  |  |
| 9 | search | grep -R "def set_empty" -n django \| sed -n '1,200p' | ok | 48k | 0.701 | 1592k |  |  |
| 10 | view | sed -n '1700,1820p' django/db/models/sql/query.py | ok | 57k | 0.705 | 1912k |  |  |
| 11 | search | grep -n "def combine" -n django/db/models/sql/query.py \| sed -n '1,200p' | ok | 67k | 0.702 | 1932k |  |  |
| 12 | view | sed -n '520,740p' django/db/models/sql/query.py | ok | 77k | 0.695 | 2042k |  |  |
| 13 | search | grep -n "class NothingNode" -n django \| sed -n '1,200p' | ok | 89k | 0.687 | 2008k |  |  |
| 14 | search | grep -R "class NothingNode" -n django \| sed -n '1,200p' | ok | 102k | 0.694 | 1764k |  |  |
| 15 | view | sed -n '1,320p' django/db/models/sql/where.py | ok | 114k | 0.674 | 2265k |  |  |
| 16 | search | grep -R "def union" -n django \| sed -n '1,200p' | ok | 128k | 0.680 | 2004k |  |  |
| 17 | view | sed -n '980,1100p' django/db/models/query.py | ok | 143k | 0.641 | 2375k |  |  |
| 18 | search | grep -R "combinator" -n django \| sed -n '1,200p' | ok | 159k | 0.641 | 2414k |  |  |
| 19 | view | sed -n '1,260p' django/db/models/sql/compiler.py | ok | 176k | 0.639 | 2963k |  | ya |

## Hanya (b): `glm-5-high::django__django-16256`

agent `glm-5-high`, T = 110 step, 4.03 Mtok, exit `Submitted`, berhenti di step 87 (0.79 T), token dipotong 1.55 Mtok (0.39). Flag heuristik pada run lengkap: loop ya, error_streak ya, no_progress ya.

| step | kategori | action_text | obs_status | c_tok (k) | p' | ĉ (k) | (b) stop | (d) stop |
|---|---|---|---|---|---|---|---|---|
| 1 | search | find /testbed -name "related_descriptors.py" \| head -5 | ok | 2k | 0.815 | 698k |  |  |
| 2 | view | wc -l /testbed/django/db/models/fields/related_descriptors.py | ok | 4k | 0.826 | 526k |  |  |
| 3 | view | head -100 /testbed/django/db/models/fields/related_descriptors.py | ok | 6k | 0.801 | 628k |  |  |
| 4 | search | grep -n "def create_reverse_many_to_one_manager" /testbed/django/db/models/fields/related_descriptor | ok | 9k | 0.813 | 480k |  |  |
| 5 | view | sed -n '630,900p' /testbed/django/db/models/fields/related_descriptors.py | ok | 12k | 0.773 | 844k |  |  |
| … | | | | | | | | |
| 73 | search | grep -r "acreate\\|aget_or_create\\|aupdate_or_create" /testbed/tests --include="*.py" \| grep -v "\.py | ok | 1741k | 0.563 | 710k |  |  |
| 74 | search | grep -B5 -A10 "acreate" /testbed/tests/basic/tests.py \| head -50 | ok | 1790k | 0.554 | 677k |  |  |
| 75 | run | cd /testbed && python -m django test tests.many_to_many.tests.ManyToManyTests --settings=tests.setti | ok | 1840k | 0.546 | 683k |  |  |
| 76 | run | cd /testbed/tests && python -m django test many_to_many --settings=test_sqlite -v2 2>&1 \| head -100 | ok | 1891k | 0.543 | 666k |  |  |
| 77 | test | cd /testbed && python runtests.py many_to_many --settings=test_sqlite -v2 2>&1 \| head -100 | ok | 1942k | 0.485 | 677k |  |  |
| 78 | view | ls /testbed/tests/*.py \| head -10 | ok | 1992k | 0.522 | 185k |  |  |
| 79 | test | cd /testbed/tests && python runtests.py many_to_many --settings=test_sqlite -v2 2>&1 \| head -150 | ok | 2043k | 0.500 | 663k |  |  |
| 80 | test | cd /testbed/tests && PYTHONPATH=/testbed:$PYTHONPATH python runtests.py many_to_many --settings=test | ok | 2094k | 0.443 | 508k |  |  |
| 81 | test | cd /testbed/tests && PYTHONPATH=/testbed:$PYTHONPATH python runtests.py async --settings=test_sqlite | ok | 2146k | 0.436 | 416k |  |  |
| 82 | view | cat /testbed/tests/async/models.py | ok | 2200k | 0.450 | 311k |  |  |
| 83 | search | grep -r "relatedmodel\\|\.create\\|\.get_or_create\\|\.update_or_create" /testbed/tests/async/*.py | ok | 2254k | 0.451 | 455k |  |  |
| 84 | view | sed -n '1000,1050p' /testbed/django/db/models/fields/related_descriptors.py | ok | 2308k | 0.444 | 375k |  |  |
| 85 | view | sed -n '1050,1080p' /testbed/django/db/models/fields/related_descriptors.py | ok | 2363k | 0.478 | 207k |  |  |
| 86 | git | cd /testbed && git checkout -- django/db/models/fields/related_descriptors.py | empty | 2419k | 0.473 | 342k |  |  |
| 87 | edit | python3 -c " ⏎ import os ⏎ os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'test_settings') ⏎  ⏎ import djan | error | 2475k | 0.418 | 622k | ya |  |
