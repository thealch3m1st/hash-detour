"""Register codebooks and deterministic synthetic fixtures."""
import numpy as np
import struct
from sha256_disturbance import K, MASK, rotate
# An injective 16-bit to 20-bit constant-weight code leaves twelve free bits.
words=np.arange(1<<20,dtype=np.uint32)
code=words[np.bitwise_count(words)==10][:65536]
inverse=np.full(1<<20,-1,dtype=np.int32)
inverse[code]=np.arange(65536)
padding=np.arange(1<<12,dtype=np.uint32)
pads=[padding[np.bitwise_count(padding)==w] for w in range(13)]

def schedule(msg):
    w = list(struct.unpack(">16I", msg + b'\x80' + bytes(23) + (256).to_bytes(8, 'big')))
    for i in range(16, 64):
        x, y = w[i-15], w[i-2]
        w.append((w[i-16] + (rotate(x,7)^rotate(x,18)^(x>>3)) + w[i-7]
                  + (rotate(y,17)^rotate(y,19)^(y>>10))) & MASK)
    return w


WORDS = schedule(bytes(range(32)))
initial = np.array([0x69969669, 0xA55AA55A, 0x55AA55AA, 0xC3C33C3C,
                    0x0FF00FF0, 0xFFFF0000, 0x3333CCCC, 0x5AA55AA5], np.uint32)
U = np.uint32
def rotate_words(x,k):
    return (x>>k)|(x<<(32-k))


def mix(a,b,c):
    return (rotate_words(a,2)^rotate_words(a,13)^rotate_words(a,22)) + ((a&b)^(c&(a^b)))


def term(e,f,g,i,w):
    return (rotate_words(e,6)^rotate_words(e,11)^rotate_words(e,25)) + (g^(e&(f^g))) + U(K[i]) + w


def step(s,i,w,reverse=False):
    if reverse:
        A,a,b,c,E,e,f,g=s
        t=A-mix(a,b,c)
        return np.stack((a,b,c,E-t,e,f,g,t-term(e,f,g,i,w)))
    a,b,c,d,e,f,g,h=s
    t=h+term(e,f,g,i,w)
    return np.stack((t+mix(a,b,c),a,b,c,d+t,e,f,g))
