/* Forward gate sweep in one dense complex64 buffer. Each pair has one writer. */
#include <stdint.h>
#include <stddef.h>
#include <omp.h>

void dense_sweep(float *state, size_t size, const int *qubits, const int *partners,
                 const float *gates, int count) {
    #pragma omp parallel
    for (int g=0; g<count; ++g) {
        size_t bit=(size_t)1<<qubits[g];
        size_t partner=partners[g]<0 ? 0 : (size_t)1<<partners[g];
        const float *m=gates+4*g;
        /* Tile long contiguous runs so the top qubit also uses all threads. */
        size_t span=bit<4096 ? bit : 4096;
        #pragma omp for schedule(static)
        for (size_t s=0; s<size/2; s+=span) {
            size_t base=((s & ~(bit-1))<<1) | (s & (bit-1));
            #pragma omp simd
            for (size_t k=0; k<span; ++k) {
                size_t lo=base+k, hi=lo+bit;
                float x=state[2*lo], y=state[2*lo+1];
                float u=state[2*hi], v=state[2*hi+1];
                float sign=(lo & partner) ? -1.f : 1.f;
                state[2*lo]=m[0]*x-m[1]*y+m[2]*u-m[3]*v;
                state[2*lo+1]=m[0]*y+m[1]*x+m[2]*v+m[3]*u;
                state[2*hi]=sign*(-m[2]*x-m[3]*y+m[0]*u+m[1]*v);
                state[2*hi+1]=sign*(-m[2]*y+m[3]*x+m[0]*v-m[1]*u);
            }
        }
    }
}
