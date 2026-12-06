# Computational checks for 0053

These files accompany the preprint *Sharp adjacency–Laplacian bounds and
Cazenave's Randić inequality* by Qirui Zhu and Jiayuan Wang.

The analytical proofs in the preprint stand on their stated mathematical
references. The script provides supplementary floating-point cross-checks
at a tolerance of 1e-9. It enumerates all 27,475 labeled connected graphs
on two through six vertices, and checks additional structured and
fixed-seed random graphs. It checks the order-based spectral bound, the
Randić bounds and equality cases from the preprint, and several auxiliary
inequalities from the earlier audit. It uses NumPy's symmetric eigensolver
and its results are numerical. The script generates all inputs locally.

Use Python 3.11 or later and install NumPy in your active environment.

    python -m pip install numpy
    python verify_0053.py

A reference run is in verification_log.txt, including the Python and
NumPy versions and the per-order counts.
