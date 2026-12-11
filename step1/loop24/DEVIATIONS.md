# loop24 deviations

## D1 (stage 1, performance only; same results)
The first stage 1 launch prepared each candidate in Python, one at a time (coefficients and tail shift). The CPU sat at 15%, and the projection was about 16 h. It was stopped during the uniform arm, at generation 10 of 30, before any run had finished and before any result was read; the cache was not yet saved.
- **Change:** candidate vectors and tail-shifted vectors are now computed vectorised from per-multiset tables (Dev.vectors). The workers still recompute the tail inside ev20.evaluate, as before.
- **Check:** identical to the per-key versions on 3,000 uniform candidates, 2,214 of them with a tail shift.
