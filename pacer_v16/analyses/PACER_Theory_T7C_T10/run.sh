set -eu
export M=. PYTHONPATH=.
python3 maps.py
clang++ -std=c++17 -O3 graph.cpp -o graph
for d in 9 13 15; do ./graph $d >$d.edges 2>$d.paths; done
