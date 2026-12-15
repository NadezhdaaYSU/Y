# @error_bound on `rosa_sineorder3` (line 2), the LLVM backend (native, --emit-llvm, --jit).
# n_k: what instruction k computes, as Y's error model reads the emitted code;
# m_k: its exact value (each literal the decimal written). Gappa's formats
# have no largest value: Y proves separately that no result overflows.
@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;
x0 = r64(in_x);  # parameter `x`, an F64
n1 = 2150310427208497b-51;
m1 = 0.954929658551372;
n2 = r64(n1 * x0);
m2 = m1 * x0;
n3 = 4647935950575487b-55;
m3 = 0.12900613773279798;
n4 = r64(x0 * x0);
m4 = x0 * x0;
n5 = r64(n4 * x0);
m5 = m4 * x0;
n6 = r64(n3 * n5);
m6 = m3 * m5;
n7 = r64(n2 - n6);
m7 = m2 - m6;
{ x0 in [-2, 2] ->
  |n7 - m7| <= 0.000000000000000710498 }
$ x0 in 256;
