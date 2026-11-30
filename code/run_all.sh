# /*
#  * Adapted Particle Swarm Optimizer Using a Levy-Guided Elite Walk:
#  * A Controlled Comparison with Swarm Algorithms
#  *
#  * Authors: Chau Van Van (1,2,*), Phayung Meesad (2,*)
#  * (1) Faculty of Information Technology, Posts and Telecommunications Institute of Technology,
#  *     Ho Chi Minh City, Vietnam. E-mail: vancv@ptit.edu.vn
#  * (2) Faculty of Information Technology and Digital Innovation,
#  *     King Mongkut's University of Technology North Bangkok, Bangkok, Thailand.
#  *     E-mail: phayung.m@itd.kmutnb.ac.th
#  * (*) Corresponding author
#  * License: MIT
#  */
set -e
PY=${PYTHON:-python}
cd "$(dirname "$0")"
$PY test_v3.py
$PY si_bench_v3.py --out ../results/final_v3 --part a
$PY si_bench_v3.py --out ../results/final_v3 --part b --datasets Wine,BreastCancer
$PY si_bench_v3.py --out ../results/final_v3 --part b --datasets Digits
$PY analyze_v3.py ../results
$PY test_v4.py
$PY si_bench_v4.py --out ../results/final_v4/raw --part ab --datasets Wine,BreastCancer
$PY si_bench_v4.py --out ../results/final_v4/raw --part b --datasets Digits
$PY analyze_v4.py ../results
