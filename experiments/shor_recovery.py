"""Continued-fraction factor recovery for an order-finding readout."""
from math import gcd
def extract(y,modulus,denominator,base):
    n,d=y,denominator
    k0,k1=1,0
    while d:
        a,rem=divmod(n,d)
        k=a*k1+k0
        if k>=modulus:
            break
        if k%2==0 and pow(base,k,modulus)==1:
            t=pow(base,k//2,modulus)
            p,q=sorted([gcd(t-1,modulus),gcd(t+1,modulus)])
            if p>1 and p*q==modulus:
                return k,p,q
        n,d=d,rem
        k0,k1=k1,k
    return None
