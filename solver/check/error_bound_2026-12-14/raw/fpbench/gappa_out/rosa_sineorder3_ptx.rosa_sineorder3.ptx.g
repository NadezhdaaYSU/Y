# @error_bound on `rosa_sineorder3` (line 2), the PTX backend.
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = r64(x0 * x0);
m1 = x0 * x0;
n2 = r64(n1 * x0);
m2 = m1 * x0;
n3 = 4647935950575487b-55;
m3 = 0.12900613773279798;
n4 = r64(n3 * n2);
m4 = m3 * m2;
n5 = 2150310427208497b-51;
m5 = 0.954929658551372;
n6 = -n4;
m6 = -m4;
n7 = r64(n5 * x0 + n6);
m7 = m5 * x0 + m6;
{ x0 in [-2, 2] ->
  |n7 - m7| <= 0.000000000000000495807 }
$ x0 in 256;
