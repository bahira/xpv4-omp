# XPv4 OMP

**Orthogonal Matching Pursuit over a 1M-atom Gabor dictionary** with the XPv4
hierarchy doing the per-step argmax of `|<r, Phi_t>|`.

The dictionary is 64 x 1,048,576 (16,384x overcomplete). At each step the
residual is correlated with all atoms; the page hierarchy prunes with a dual
`|.|` bound on `+r` and `-r`, then the support is orthonormalized by
Gram-Schmidt. The XPv4 argmax is compared to a brute-force OMP.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

8-sparse signal, 8 OMP steps:

| metric | value |
|---|---:|
| build | 578.54 ms |
| XPv4 OMP | 86.742 ms |
| brute-force OMP | 272.25 ms |
| speedup | 3.1x |
| chunks opened | 192,093 / 524,288 (36.6%) |
| argmax vs brute force, step by step | **8/8 (identical)** |
| **planted support recovered** | **1/8** |
| final residual `||r||` | 0.534 |

## Honest read

The XPv4 search is exact: it picks the same atom as brute force at every step.
But OMP itself fails on this dictionary: it recovers only **1 of the 8** planted
atoms and leaves a large residual (0.534). A 16,384x overcomplete Gabor
dictionary is highly coherent, so OMP's greedy support selection is unstable
regardless of how exact the argmax is.

This was checked with a third, independent implementation
([`diag_omp.py`](diag_omp.py), plain numpy): it selects the *identical* support

    224333 701999 541699 1002320 112 418153 843697 150592

as both the C brute force and XPv4, with the same residual (0.5344). Three
implementations agreeing rules out a search bug; the failure is the algorithm.

The cause is measured: the maximum pairwise coherence among the planted atoms
is **0.502**, against OMP's sufficient recovery condition `mu < 1/(2K-1) =
0.067` for K=8. The two closest atoms (12345 and 118902) already have 0.502, so
even K=2 fails (0/2 recovered); K=1 recovers exactly. The curve is in
`diag_omp.py` output.

So the pasted label "Compressed Sensing Exact" is not supported by the run: what
is exact is the search, not the recovery. The author's 11.3x was on 8 cores;
here it is 2.8-3.1x.

## Honest limits

- One signal, one dictionary, one noise-free realization; no success-rate
  statistics.
- The 36.6% chunk fraction shows the bound prunes only partially on a coherent
  dictionary.
- Matching brute force only proves the search is exact, not that OMP is a good
  recovery algorithm here.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_omp.c -o xp_omp -lm
./xp_omp
```

Exits 0 when the XPv4 support matches brute force (it does), not when it matches
the planted support (it does not).

## License

MIT.
