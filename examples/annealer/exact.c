// Origin: written by Claude Opus 5.6, 2026-12-28.
// Exact ground-state energy of an L x L +/-1 torus (even L <= 16), by a min-plus transfer
// over all 2^L row states, once per state of row 0 (halved by the global flip).
// usage: exact L THREADS < file of 2*L*L bits (jr then jd; 1 = coupling -1)
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int L, T, S; static int jr[256], jd[256]; static int16_t *H; static int best[64];
static void *work(void *p) {
  int id = (int)(intptr_t)p, b = 1 << 14;
  int16_t *d = aligned_alloc(64, (S*2 + 63)/64*64);
  for (int s0 = id; s0 < S/2; s0 += T) {
    for (int k = 0; k < S; k++) d[k] = 10000;
    d[s0] = 0;
    for (int r = 0; r < L; r++) {
      const int16_t *h = H + (size_t)r*S;
      for (int k = 0; k < S; k++) d[k] += h[k];
      for (int c = 0; c < L; c++) {            // swap spin c of this row for spin c of the next
        int w = 1 << c; int16_t J = jd[r*L + c] ? -1 : 1;
        for (int a = 0; a < S; a += 2*w) for (int k = a; k < a + w; k++) {
          int16_t x = d[k], y = d[k+w], p = x - J, q = y + J, m = x + J, n = y - J;
          d[k] = p < q ? p : q; d[k+w] = m < n ? m : n;
        }
      }
    }
    if (d[s0] < b) b = d[s0];
  }
  best[id] = b; free(d); return 0;
}
int main(int c, char **v) {
  L = atoi(v[1]); T = atoi(v[2]); S = 1 << L;
  for (int i = 0; i < 2*L*L; i++) { int x; if (scanf("%1d", &x) != 1) return 2; if (i < L*L) jr[i] = x; else jd[i-L*L] = x; }
  H = malloc((size_t)L*S*2);
  for (int r = 0; r < L; r++) for (int k = 0; k < S; k++) { int e = 0;
    for (int q = 0; q < L; q++) { int eq = ((k>>q)&1) == ((k>>((q+1)%L))&1); e -= (eq ? 1 : -1) * (jr[r*L+q] ? -1 : 1); }
    H[(size_t)r*S+k] = e; }
  pthread_t t[64]; for (int i = 0; i < T; i++) pthread_create(&t[i], 0, work, (void*)(intptr_t)i);
  int b = 1 << 14; for (int i = 0; i < T; i++) { pthread_join(t[i], 0); if (best[i] < b) b = best[i]; }
  printf("%d\n", b); return 0;
}
