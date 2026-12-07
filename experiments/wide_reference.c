/* Single-threaded complex128 reference. Pairs for a vertex are disjoint. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

void evolve_wide(int count, int vertices, int depth, const int16_t *scores,
                 const int32_t *pairs, const int64_t *offsets, const int32_t *layers,
                 double *amp) {
    const double pi = acos(-1.0);
    for (int layer = 0; layer < depth; ++layer) {
        const double theta = layers[2*layer+1] * pi / 32;
        const double c = cos(theta), s = sin(theta);
        double pc[32], ps[32];
        for (int i = 0; i < 32; ++i) {
            double angle = -(layers[2*layer] * i) * pi / 16;
            pc[i] = cos(angle);
            ps[i] = sin(angle);
        }
        for (int i = 0; i < count; ++i) {
            int k = scores[i] & 31;
            double re = amp[2*i], im = amp[2*i+1];
            amp[2*i] = pc[k]*re - ps[k]*im;
            amp[2*i+1] = ps[k]*re + pc[k]*im;
        }
        for (int q = 0; q < vertices; ++q) {
            for (int64_t p = offsets[q]; p < offsets[q+1]; ++p) {
                int a = 2*pairs[2*p], b = 2*pairs[2*p+1];
                double ar = amp[a], ai = amp[a+1], br = amp[b], bi = amp[b+1];
                amp[a] = c*ar + s*bi;
                amp[a+1] = c*ai - s*br;
                amp[b] = c*br + s*ai;
                amp[b+1] = c*bi - s*ar;
            }
        }
    }
}
