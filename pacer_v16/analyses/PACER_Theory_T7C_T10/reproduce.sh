set -eu
export M=. PYTHONPATH=.
python3 gen.py
bash run.sh
python3 pack.py >pack.log
python3 frontier.py
python3 stream.py
python3 transient.py >transient.log
python3 verify.py >verify.log
python3 controls.py >controls.log
